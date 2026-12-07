#include "cli.h"
#include "serve.h"

#include "engine/options.h"
#include "engine/pipeline.h"

#include <cuda_runtime.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include <cerrno>
#include <csignal>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <list>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace h3::cli {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

constexpr std::size_t k_max_headers = 64u << 10, k_max_body = 64u << 20, k_stream_chunk = 64u << 10;
constexpr int k_io_deadline_s = 30, k_poll_ms = 25;

std::atomic<bool> g_stop{false};
static_assert(std::atomic<bool>::is_always_lock_free);

#ifdef _WIN32
using Socket = SOCKET;
constexpr Socket k_invalid_sock = INVALID_SOCKET;
void close_sock(Socket s) { if (s != k_invalid_sock) ::closesocket(s); }
void disable_sock_inherit(Socket s) { ::SetHandleInformation(reinterpret_cast<HANDLE>(s), HANDLE_FLAG_INHERIT, 0); }
void set_sock_timeout(Socket s, int opt, int sec) {
  const DWORD ms = static_cast<DWORD>(sec) * 1000u;
  ::setsockopt(s, SOL_SOCKET, opt, reinterpret_cast<const char*>(&ms), sizeof(ms));
}
bool sock_retryable() { const int e = ::WSAGetLastError(); return e == WSAEINTR || e == WSAETIMEDOUT || e == WSAEWOULDBLOCK; }
bool sock_eintr() { return ::WSAGetLastError() == WSAEINTR; }
std::string sock_err() { return "WSA error " + std::to_string(::WSAGetLastError()); }
std::ptrdiff_t sock_send(Socket s, const char* p, std::size_t n) { return ::send(s, p, int(std::min<std::size_t>(n, 1u << 20)), 0); }
std::ptrdiff_t sock_recv(Socket s, char* p, std::size_t n) { return ::recv(s, p, int(n), 0); }
int wait_sock_readable(Socket s, int timeout_ms) {
  fd_set rfds;
  FD_ZERO(&rfds);
  FD_SET(s, &rfds);
  timeval tv{.tv_sec = timeout_ms / 1000, .tv_usec = (timeout_ms % 1000) * 1000};
  return ::select(0, &rfds, nullptr, nullptr, &tv);
}
BOOL WINAPI win_ctrl(DWORD c) { if (c <= CTRL_CLOSE_EVENT) { g_stop.store(true, std::memory_order_release); return TRUE; } return FALSE; }
struct WsaGuard {
  WsaGuard() { WSADATA w{}; if (::WSAStartup(MAKEWORD(2, 2), &w) != 0) throw std::runtime_error("serve: WSAStartup failed"); }
  ~WsaGuard() { ::WSACleanup(); }
};
#else
using Socket = int;
constexpr Socket k_invalid_sock = -1;
void close_sock(Socket s) { if (s >= 0) ::close(s); }
void disable_sock_inherit(Socket s) { (void)::fcntl(s, F_SETFD, FD_CLOEXEC); }
void set_sock_timeout(Socket s, int opt, int sec) {
  timeval tv{.tv_sec = sec, .tv_usec = 0};
  ::setsockopt(s, SOL_SOCKET, opt, &tv, sizeof(tv));
}
bool sock_retryable() { return errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK; }
bool sock_eintr() { return errno == EINTR; }
std::string sock_err() { return std::strerror(errno); }
std::ptrdiff_t sock_send(Socket s, const char* p, std::size_t n) { return ::send(s, p, n, MSG_NOSIGNAL); }
std::ptrdiff_t sock_recv(Socket s, char* p, std::size_t n) { return ::recv(s, p, n, 0); }
int wait_sock_readable(Socket s, int timeout_ms) {
  pollfd pfd{.fd = s, .events = POLLIN, .revents = 0};
  return ::poll(&pfd, 1, timeout_ms);
}
void handle_signal(int) { g_stop.store(true, std::memory_order_release); }
#endif

struct SocketGuard {
  Socket fd = k_invalid_sock;
  explicit SocketGuard(Socket f) : fd(f) {}
  ~SocketGuard() { close_sock(fd); }
  SocketGuard(const SocketGuard&) = delete;
  SocketGuard& operator=(const SocketGuard&) = delete;
};

double since_ms(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

bool send_all(Socket fd, const char* p, std::size_t left) {
  while (left > 0) {
    const std::ptrdiff_t n = sock_send(fd, p, left);
    if (n < 0 && sock_eintr()) continue;
    if (n <= 0) return false;
    p += n, left -= std::size_t(n);
  }
  return true;
}

void send_response(Socket fd, const HttpResponse& res) {
  if (res.file_path.empty()) {
    const std::string head = format_http_head(res, res.body.size());
    if (send_all(fd, head.data(), head.size()) && !res.body.empty())
      send_all(fd, res.body.data(), res.body.size());
    return;
  }
  std::ifstream in(res.file_path, std::ios::binary | std::ios::ate);
  if (!in) {
    const HttpResponse err = json_response(404, openai_error(404, "content file not found"));
    send_response(fd, err);
    return;
  }
  const auto total = in.tellg();
  in.seekg(0);
  const std::string head = format_http_head(res, total > 0 ? static_cast<std::size_t>(total) : 0u);
  if (!send_all(fd, head.data(), head.size())) return;
  std::vector<char> buf(k_stream_chunk);
  while (in) {
    in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    const auto got = in.gcount();
    if (got <= 0) break;
    if (!send_all(fd, buf.data(), static_cast<std::size_t>(got))) break;
  }
}

bool is_stopped(const std::atomic<bool>& local_stop, const std::atomic<bool>* ext_stop) noexcept {
  return local_stop.load(std::memory_order_acquire) || (ext_stop && ext_stop->load(std::memory_order_acquire));
}

std::ptrdiff_t recv_bounded(Socket fd, char* chunk, std::size_t want, Clock::time_point deadline,
                            const std::atomic<bool>& local_stop, const std::atomic<bool>* ext_stop) {
  while (true) {
    if (is_stopped(local_stop, ext_stop)) throw std::runtime_error("server shutting down");
    const auto now = Clock::now();
    if (now >= deadline) throw std::runtime_error("HTTP request timed out");
    const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
    const int wait_ms = static_cast<int>(std::clamp<long long>(rem_ms, 1, k_poll_ms));
    const int ready = wait_sock_readable(fd, wait_ms);
    if (ready == 0) continue;
    if (ready < 0) {
      if (sock_eintr()) continue;
      return -1;
    }
    const std::ptrdiff_t n = sock_recv(fd, chunk, want);
    if (n < 0 && sock_retryable()) continue;
    return n;
  }
}

HttpRequest read_http(Socket fd, const std::atomic<bool>& local_stop, const std::atomic<bool>* ext_stop) {
  const auto deadline = Clock::now() + std::chrono::seconds(k_io_deadline_s);
  std::string buf;
  buf.reserve(4096);
  char chunk[4096];
  std::size_t hdr_end = std::string::npos;
  while (hdr_end == std::string::npos) {
    const std::ptrdiff_t n = recv_bounded(fd, chunk, sizeof chunk, deadline, local_stop, ext_stop);
    if (n <= 0) throw std::runtime_error("client closed connection before headers completed");
    buf.append(chunk, std::size_t(n));
    hdr_end = buf.find("\r\n\r\n");
    if (buf.size() > k_max_headers && hdr_end == std::string::npos) throw std::runtime_error("HTTP headers too large");
  }
  HttpRequest req = parse_http_request(buf);
  if (req.method == "POST" && req.path != "/free" && !req.has_content_length)
    throw std::runtime_error("POST request requires Content-Length header");
  if (req.content_length > k_max_body) throw BadRequest("HTTP body exceeds 64 MiB limit", std::nullopt, 413);
  while (req.body.size() < req.content_length) {
    const std::ptrdiff_t n =
        recv_bounded(fd, chunk, std::min(sizeof chunk, req.content_length - req.body.size()), deadline, local_stop, ext_stop);
    if (n <= 0) throw std::runtime_error("client closed connection before body completed");
    req.body.append(chunk, std::size_t(n));
  }
  if (req.has_content_length && req.body.size() > req.content_length) req.body.resize(req.content_length);
  return req;
}

struct ServerState {
  h3_engine* engine = nullptr;
  int device = 0;
  ServeOptionPolicy policy;
  std::vector<std::string> last_options;
  std::vector<parse::ModelRoot> model_roots;
  engine::VideoEncodeOptions video_encode{};
  std::mutex render_mu;
};

std::pair<std::uint64_t, std::uint64_t> query_vram_mb(int device) {
  std::size_t free_b = 0, total_b = 0;
  (void)cudaSetDevice(device);
  (void)cudaMemGetInfo(&free_b, &total_b);
  return {std::uint64_t(free_b >> 20), std::uint64_t(total_b >> 20)};
}

void relay_progress(void* ctx, const h3_progress_event* ev) {
  if (!ctx || !ev) return;
  const auto* fn = static_cast<const ProgressFn*>(ctx);
  if (!(*fn)) return;
  int pct = 0;
  switch (ev->stage) {
    case H3_STAGE_ENCODE_START: pct = 5; break;
    case H3_STAGE_ENCODE_DONE: pct = 15; break;
    case H3_STAGE_SAMPLE_START: pct = 16; break;
    case H3_STAGE_BLOCK:
      if (ev->steps > 0 && ev->blocks > 0) {
        const double frac = (double(ev->step) + double(ev->block) / double(ev->blocks)) / double(ev->steps);
        pct = 16 + static_cast<int>(std::clamp(frac, 0.0, 1.0) * 70.0);
      }
      break;
    case H3_STAGE_STEP_X0:
      if (ev->steps > 0) pct = 16 + static_cast<int>(std::clamp(double(ev->step + 1) / double(ev->steps), 0.0, 1.0) * 70.0);
      break;
    case H3_STAGE_DECODE_START: pct = 88; break;
    case H3_STAGE_DECODE_DONE: pct = 96; break;
    case H3_STAGE_DONE: pct = 99; break;
    default: return;
  }
  if (pct > 0) (*fn)(pct);
}

struct ProgressGuard {
  h3_engine* engine = nullptr;
  ~ProgressGuard() { if (engine) h3_set_progress(engine, nullptr, nullptr); }
};

std::string find_option_value(std::span<const std::string> opts, std::string_view key) {
  std::string out;
  for (const std::string& o : opts) {
    const auto [k, v, has_eq] = parse::split_pair(o, true);
    if (has_eq && k == key) out = std::string(v);
  }
  return out;
}

RenderResult execute_render(ServerState& st, const RenderJob& job, const ProgressFn& on_progress) {
  const auto wall_t0 = Clock::now();
  RefBundle refs;
  std::vector<std::string> job_opts;
  std::vector<std::string> eff_options;
  int width = job.width, height = job.height;
  const fs::path out_path(job.out);
  const int frames = (job.frames == 0 && is_image_output_ext(out_path)) ? 1 : job.frames;
  engine::VideoEncodeOptions encode = st.video_encode;
  if (job.crf) encode.crf = *job.crf;
  if (job.pix_fmt) encode.pix_fmt = *job.pix_fmt;
  try {
    engine::validate_video_encode(encode);
    for (const std::string& spec : job.refs) refs.add(spec);
    if (!job.size.empty()) apply_size_spec(job.size, width, height, job_opts, "size");
    if ((width != 0 || height != 0) && (width <= 0 || height <= 0))
      throw std::runtime_error("width and height must both be positive");
    if (!job.audio.empty()) job_opts.push_back("audio=" + job.audio);
    job_opts.insert(job_opts.end(), job.options.begin(), job.options.end());

    std::string resolved_ckpt = st.policy.startup_checkpoint;
    std::string target_family = st.policy.startup_family;
    const std::string req_ckpt = find_option_value(job_opts, "checkpoint");
    if (!req_ckpt.empty()) {
      const fs::path ckpt_path = parse::resolve_model(req_ckpt, "diffusion_models", st.model_roots, "checkpoint");
      resolved_ckpt = ckpt_path.string();
      if (const auto probed = probe_cached(ckpt_path); probed && probed->family) {
        target_family = probed->spec.family ? std::string(probed->spec.family) : std::string(probed->family->name);
      } else {
        target_family.clear();
      }
    }
    eff_options = build_effective_options(st.policy, resolved_ckpt, target_family, job_opts);
    check_audio_ref_mode(refs.audios.size(), eff_options);
  } catch (const std::exception& e) {
    throw BadRequest(e.what());
  }

  const auto io_in_t0 = Clock::now();
  const LoadedRefs media = load_render_refs(refs, frames);
  const double io_in_ms = since_ms(io_in_t0);

  const h3_inputs inputs = build_inputs(media.guide_views, media.sheet_views, media.audio_views, job.prompt,
                                        width, height, frames, job.seed, job.prompt_neg, job.cfg);

  OwnedOutput owned;
  double dit_ms = 0;
  double out_fps = double(k_default_video_fps);
  {
    std::lock_guard<std::mutex> lock(st.render_mu);
    if (eff_options != st.last_options) {
      std::vector<const char*> ptrs = {"reset=on"};
      ptrs.reserve(eff_options.size() + 1);
      for (const std::string& o : eff_options) ptrs.push_back(o.c_str());
      if (h3_set(st.engine, ptrs.data(), int(ptrs.size()))) {
        st.last_options.clear();
        throw std::runtime_error(h3_error(st.engine));
      }
      st.last_options = eff_options;
    }
    ProgressGuard pguard{on_progress ? st.engine : nullptr};
    if (on_progress) h3_set_progress(st.engine, relay_progress, const_cast<ProgressFn*>(&on_progress));
    h3_outputs out{};
    if (h3_render(st.engine, &inputs, &out)) throw std::runtime_error(h3_error(st.engine));
    if (out.step_ms && out.steps > 0) dit_ms = std::accumulate(out.step_ms, out.step_ms + out.steps, 0.0);
    h3_output_spec spec{};
    h3_get_output_spec(st.engine, &spec);
    if (spec.fps > 0.f) out_fps = double(spec.fps);
    owned = copy_output(out);
  }

  const auto io_out_t0 = Clock::now();
  if (out_path.has_parent_path()) fs::create_directories(out_path.parent_path());
  const h3_outputs v = owned.view();
  write_output_media(v, out_path, encode, out_fps);
  return RenderResult{
      job.out, since_ms(wall_t0), dit_ms, v.encode_ms, v.pack_ms, v.restore_ms,
      v.sample_ms, v.decode_ms, io_in_ms + since_ms(io_out_t0), v.is_cache_hit != 0,
      v.frame_count, v.width, v.height, v.audio_samples, v.audio_rate,
  };
}

void handle_client(Socket client_fd, ApiRouter& router, const std::atomic<bool>& local_stop,
                   const std::atomic<bool>* ext_stop) {
  SocketGuard fd_guard{client_fd};
  set_sock_timeout(client_fd, SO_SNDTIMEO, k_io_deadline_s);
  try {
    const HttpRequest req = read_http(client_fd, local_stop, ext_stop);
    send_response(client_fd, router.dispatch(req));
  } catch (const BadRequest& e) {
    send_response(client_fd, json_response(e.status, openai_error(e.status, e.what(), e.param)));
  } catch (const std::exception& e) {
    send_response(client_fd, json_response(400, openai_error(400, e.what())));
  }
}

struct WorkerSlot {
  std::thread thread;
  bool done = false;
};

struct WorkerPool {
  std::mutex mu;
  std::condition_variable cv;
  int active = 0;
  int max_workers = 64;
  std::list<WorkerSlot> slots;

  explicit WorkerPool(int limit) : max_workers(std::max(1, limit)) {}

  void collect_finished(std::vector<std::thread>& out) {
    std::lock_guard<std::mutex> lk(mu);
    for (auto it = slots.begin(); it != slots.end();) {
      if (it->done) {
        if (it->thread.joinable()) out.push_back(std::move(it->thread));
        it = slots.erase(it);
      } else {
        ++it;
      }
    }
  }

  void reap_finished() {
    std::vector<std::thread> to_join;
    collect_finished(to_join);
    for (std::thread& t : to_join) t.join();
  }

  void wait_idle() {
    std::vector<std::thread> to_join;
    {
      std::unique_lock<std::mutex> lk(mu);
      cv.wait(lk, [&] { return active == 0; });
      for (WorkerSlot& s : slots) {
        if (s.thread.joinable()) to_join.push_back(std::move(s.thread));
      }
      slots.clear();
    }
    for (std::thread& t : to_join) t.join();
  }
};

void install_signals() {
  g_stop.store(false, std::memory_order_release);
#ifdef _WIN32
  ::SetConsoleCtrlHandler(win_ctrl, TRUE);
#else
  std::signal(SIGPIPE, SIG_IGN);
  struct sigaction sa{};
  sa.sa_handler = handle_signal;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGINT, &sa, nullptr);
  sigaction(SIGTERM, &sa, nullptr);
#endif
}

Socket open_listener(const std::string& host, int port, std::string& bind_host, int& bound_port) {
  const Socket listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd == k_invalid_sock) throw std::runtime_error("serve: socket() failed: " + sock_err());
  SocketGuard fd_guard{listen_fd};
  disable_sock_inherit(listen_fd);
  int reuse = 1;
  ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&reuse), sizeof(reuse));

  bind_host = (ascii_lower(host) == "localhost") ? std::string("127.0.0.1") : host;
  sockaddr_in addr{};
  addr.sin_family = AF_INET, addr.sin_port = htons(static_cast<std::uint16_t>(port));
  if (::inet_pton(AF_INET, bind_host.c_str(), &addr.sin_addr) != 1)
    throw std::runtime_error("serve: invalid IPv4 listen address  + host + ");
  if (::bind(listen_fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0)
    throw std::runtime_error("serve: bind(" + bind_host + ":" + std::to_string(port) + ") failed: " + sock_err());
  if (::listen(listen_fd, SOMAXCONN) != 0) throw std::runtime_error("serve: listen() failed: " + sock_err());

  sockaddr_in actual{};
  socklen_t actual_len = sizeof(actual);
  if (::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&actual), &actual_len) != 0)
    throw std::runtime_error("serve: getsockname() failed: " + sock_err());
  bound_port = static_cast<int>(ntohs(actual.sin_port));

  fd_guard.fd = k_invalid_sock;
  return listen_fd;
}

void accept_client(Socket client_fd, ApiRouter& router, WorkerPool& pool, const std::atomic<bool>& local_stop,
                   const std::atomic<bool>* ext_stop) {
  pool.reap_finished();
  std::list<WorkerSlot>::iterator slot_it;
  bool busy = false;
  {
    std::lock_guard<std::mutex> lk(pool.mu);
    if (pool.active >= pool.max_workers) {
      busy = true;
    } else {
      ++pool.active;
      slot_it = pool.slots.emplace(pool.slots.end());
    }
  }
  if (busy) {
    set_sock_timeout(client_fd, SO_SNDTIMEO, 2);
    send_response(client_fd, json_response(503, openai_error(503, "server busy")));
    close_sock(client_fd);
    return;
  }
  WorkerSlot* slot = &*slot_it;
  try {
    std::thread worker([client_fd, &router, &pool, slot, &local_stop, ext_stop] {
      try { handle_client(client_fd, router, local_stop, ext_stop); } catch (...) {}
      std::lock_guard<std::mutex> lk(pool.mu);
      slot->done = true;
      --pool.active;
      pool.cv.notify_all();
    });
    std::lock_guard<std::mutex> lk(pool.mu);
    slot->thread = std::move(worker);
  } catch (...) {
    close_sock(client_fd);
    std::lock_guard<std::mutex> lk(pool.mu);
    pool.slots.erase(slot_it);
    --pool.active;
    pool.cv.notify_all();
  }
}

}

struct HttpServer::Impl {
#ifdef _WIN32
  WsaGuard wsa;
#endif
  ApiRouter& router;
  std::string bind_host;
  int bound_port = 0;
  int max_workers = 64;
  Socket listen_fd = k_invalid_sock;
  std::atomic<bool> stop_flag{false};

  Impl(ApiRouter& r, const std::string& host, int port, int workers)
      : router(r), max_workers(std::max(1, workers)) {
    listen_fd = open_listener(host, port, bind_host, bound_port);
  }

  ~Impl() noexcept { close_sock(listen_fd); }
};

HttpServer::HttpServer(ApiRouter& router, std::string host, int port, int max_workers)
    : impl_(std::make_unique<Impl>(router, host, port, max_workers)) {}

HttpServer::~HttpServer() noexcept = default;

int HttpServer::port() const noexcept { return impl_->bound_port; }
const std::string& HttpServer::host() const noexcept { return impl_->bind_host; }
void HttpServer::stop() noexcept { impl_->stop_flag.store(true, std::memory_order_release); }

void HttpServer::run(const std::atomic<bool>* external_stop) {
  WorkerPool pool(impl_->max_workers);
  while (!is_stopped(impl_->stop_flag, external_stop)) {
    if (wait_sock_readable(impl_->listen_fd, k_poll_ms) <= 0) continue;
    sockaddr_in peer{};
    socklen_t peer_len = sizeof(peer);
    const Socket client_fd = ::accept(impl_->listen_fd, reinterpret_cast<sockaddr*>(&peer), &peer_len);
    if (client_fd == k_invalid_sock) {
      if (!sock_eintr() && !is_stopped(impl_->stop_flag, external_stop))
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      continue;
    }
    disable_sock_inherit(client_fd);
    accept_client(client_fd, impl_->router, pool, impl_->stop_flag, external_stop);
  }
  pool.wait_idle();
}

namespace {

Socket connect_tcp(const std::string& host, int port) {
  const Socket fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd == k_invalid_sock) throw std::runtime_error("connect_tcp: socket() failed: " + sock_err());
  SocketGuard guard{fd};
  disable_sock_inherit(fd);
  set_sock_timeout(fd, SO_RCVTIMEO, 10);
  set_sock_timeout(fd, SO_SNDTIMEO, 10);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(static_cast<std::uint16_t>(port));
  if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1)
    throw std::runtime_error("connect_tcp: invalid IPv4 address  + host + ");
  if (::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0)
    throw std::runtime_error("connect_tcp: connect() failed: " + sock_err());
  guard.fd = k_invalid_sock;
  return fd;
}

}

RawHttpReply http_raw_exchange(const std::string& host, int port, std::string_view raw_request,
                               bool close_after_write) {
  const Socket fd = connect_tcp(host, port);
  SocketGuard guard{fd};
  if (!raw_request.empty()) (void)send_all(fd, raw_request.data(), raw_request.size());
  if (close_after_write) return {};
  std::string raw;
  char chunk[4096];
  for (;;) {
    const std::ptrdiff_t n = sock_recv(fd, chunk, sizeof chunk);
    if (n < 0 && sock_eintr()) continue;
    if (n <= 0) break;
    raw.append(chunk, static_cast<std::size_t>(n));
  }
  RawHttpReply out;
  const std::size_t sep = raw.find("\r\n\r\n");
  if (sep == std::string::npos) {
    out.head = std::move(raw);
    return out;
  }
  out.head = raw.substr(0, sep);
  out.body = raw.substr(sep + 4);
  const std::size_t sp1 = out.head.find(' ');
  if (sp1 != std::string::npos) {
    const std::size_t sp2 = out.head.find(' ', sp1 + 1);
    const std::string_view code = std::string_view(out.head).substr(sp1 + 1, sp2 == std::string::npos ? std::string::npos : sp2 - sp1 - 1);
    int st = 0;
    if (read_integer(code, st)) out.status = st;
  }
  return out;
}

RawTcpConn::RawTcpConn(const std::string& host, int port)
    : fd_(static_cast<std::intptr_t>(connect_tcp(host, port))) {}

RawTcpConn::~RawTcpConn() noexcept { close(); }

bool RawTcpConn::write_all(std::string_view data) noexcept {
  if (fd_ < 0) return false;
  return send_all(static_cast<Socket>(fd_), data.data(), data.size());
}

void RawTcpConn::close() noexcept {
  if (fd_ >= 0) {
    close_sock(static_cast<Socket>(fd_));
    fd_ = -1;
  }
}

int serve(const ServeConfig& cfg) {
  install_signals();

  const auto start = Clock::now();
  ServerState st;
  st.device = cfg.device;
  st.video_encode = cfg.video_encode;
  partition_startup_options(cfg.engine_options, st.policy);

  std::vector<std::string> open_options;
  open_options.push_back("preload-codecs=on");
  open_options.insert(open_options.end(), cfg.engine_options.begin(), cfg.engine_options.end());

  std::vector<const char*> ptrs;
  ptrs.reserve(open_options.size());
  for (const std::string& o : open_options) ptrs.push_back(o.c_str());
  st.engine = h3_open(ptrs.data(), int(ptrs.size()));
  if (!st.engine) throw std::runtime_error(h3_error(nullptr));
  struct EngineGuard { h3_engine*& p; ~EngineGuard() { if (p) h3_close(p); } } eng_guard{st.engine};

  h3_output_spec init_spec{};
  h3_get_output_spec(st.engine, &init_spec);
  st.policy.startup_family = init_spec.family ? init_spec.family : "";
  st.policy.startup_checkpoint = engine::resolved_checkpoint(st.engine).string();
  st.last_options = build_effective_options(st.policy, st.policy.startup_checkpoint, st.policy.startup_family, {});

  cudaDeviceProp props{};
  const std::string gpu_name = (cudaGetDeviceProperties(&props, cfg.device) == cudaSuccess)
                                   ? parse::clean_gpu_name(props.name)
                                   : "CUDA GPU";

  const std::string explicit_models = find_option_value(st.policy.global_options, "models");
  const fs::path models_dir = parse::resolve_models_dir(explicit_models);
  st.model_roots = parse::model_search_roots(explicit_models);
  const std::string active_model = !st.policy.startup_checkpoint.empty()
                                       ? fs::path(st.policy.startup_checkpoint).filename().string()
                                       : engine::render_meta(st.engine).model;

  const engine::ModelSpec startup_spec = [&] {
    if (!st.policy.startup_checkpoint.empty()) {
      if (auto p = probe_cached(st.policy.startup_checkpoint)) return p->spec;
    }
    engine::ModelSpec s{};
    s.family = init_spec.family ? init_spec.family : "";
    s.latent_channels = init_spec.latent_c;
    s.default_fps = init_spec.fps;
    s.supports_video = init_spec.fps > 0.f;
    return s;
  }();

  RenderBackend backend;
  backend.gpu_name = gpu_name;
  backend.default_model = active_model;
  backend.models_dir = models_dir;
  backend.model_roots = st.model_roots;
  backend.preload_codecs = serves_preloaded_codecs(st.policy.global_options);
  backend.resolve_spec = [startup_spec, default_model = active_model,
                          roots = st.model_roots](std::string_view model) -> std::optional<engine::ModelSpec> {
    const std::string low = ascii_lower(model);
    if (model.empty() || low == "default" || low == "tela" || model == default_model) return startup_spec;
    return probe_model_in_roots(model, roots);
  };
  backend.vram_mb = [&] { return query_vram_mb(st.device); };
  backend.free_vram = [&] {
    std::lock_guard<std::mutex> lock(st.render_mu);
    if (h3_free_vram(st.engine)) throw std::runtime_error(h3_error(st.engine));
    return query_vram_mb(st.device);
  };
  backend.render = [&](const RenderJob& job, const ProgressFn& on_progress) {
    return execute_render(st, job, on_progress);
  };

  ApiRouter router(std::move(backend));
  HttpServer server(router, cfg.host, cfg.port);

  std::fprintf(stderr, "tela serve: listening on %s:%d gpu=%s model=%s ready_s=%.2f\n",
               server.host().c_str(), server.port(), gpu_name.c_str(), active_model.c_str(), since_ms(start) / 1000.0);
  std::fflush(stderr);

  server.run(&g_stop);
  router.shutdown();
  std::fprintf(stderr, "tela serve: shutdown complete (renders=%llu)\n",
               static_cast<unsigned long long>(router.renders()));
  std::fflush(stderr);
  return 0;
}

namespace http {

int run(const std::vector<std::string>& args) {
  ServeConfig cfg;
  bool has_crf = false;
  for (FlagCursor cur{args, 0, false}; !cur.done();) {
    auto [key, eq] = cur.next();
    if (key == "port") {
      cfg.port = parse_flag_int<int>(key, cur.need(key, eq));
      if (cfg.port <= 0 || cfg.port > 65535) usage("--port must be in 1..65535");
    } else if (key == "listen") std::tie(cfg.host, cfg.port) = parse_listen_addr(cur.need(key, eq));
    else if (key == "device") {
      const std::string val = cur.need(key, eq);
      cfg.device = parse_flag_int<int>(key, val);
      cfg.engine_options.push_back("device=" + val);
    } else if (!parse_video_encode_flag(key, eq, cur, cfg.video_encode, has_crf))
      push_engine_opt(cfg.engine_options, key, cur.opt(eq));
  }
  resolve_video_encode(cfg.video_encode, has_crf);
  return serve(cfg);
}

}

}
