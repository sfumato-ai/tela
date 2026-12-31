#include "common/test_support.h"
#include "core/bf16.h"
#include "core/f16.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace tela;
namespace fs = std::filesystem;
using check::error_of;
using check::require;

void write_raw(const fs::path& p, std::string_view bytes) {
  if (!p.parent_path().empty()) fs::create_directories(p.parent_path());
  std::FILE* fp = os::open_file_write(p);
  require(fp != nullptr, "open_file_write failed: " + p.string());
  if (!bytes.empty()) {
    require(std::fwrite(bytes.data(), 1, bytes.size(), fp) == bytes.size(), "fwrite failed");
  }
  require(std::fclose(fp) == 0, "fclose failed");
}

void write_st_wire(const fs::path& p, std::uint64_t hdr_len, std::string_view hdr, std::string_view body = {}) {
  std::string buf(8, '\0');
  std::memcpy(buf.data(), &hdr_len, 8);
  buf.append(hdr);
  buf.append(body);
  write_raw(p, buf);
}

std::size_t count_tmp_files(const fs::path& dir) {
  std::size_t n = 0;
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) return 0;
  for (const auto& e : fs::directory_iterator(dir, ec)) {
    if (e.path().filename().string().find(".tmp.") != std::string::npos) ++n;
  }
  return n;
}

double oracle_e4m3(std::uint8_t code) noexcept {
  const bool neg = (code & 0x80u) != 0;
  const std::uint8_t mag = static_cast<std::uint8_t>(code & 0x7Fu);
  if (mag == 0x7Fu) return std::numeric_limits<double>::quiet_NaN();
  const int exp = (mag >> 3) & 0x0F;
  const int mant = mag & 0x07;
  double val = 0.0;
  if (exp == 0) {
    val = static_cast<double>(mant) / 512.0;
  } else {
    val = (1.0 + static_cast<double>(mant) / 8.0) * std::ldexp(1.0, exp - 7);
  }
  return neg ? -val : val;
}

int test_corrupt_parser_matrix(const fs::path& root) {
  int cells = 0;
  auto expect_fail = [&](const std::string& tag, const fs::path& path) {
    const std::string err = error_of([&] {
      const Safetensors st(path);
      for (const std::string& name : st.names()) (void)st.at(name);
    });
    require(!err.empty(), "expected parser failure for " + tag);
    ++cells;
  };

  const fs::path p0 = root / "01_empty.safetensors";
  write_raw(p0, "");
  expect_fail("empty_0b", p0);

  const fs::path p7 = root / "02_7bytes.safetensors";
  write_raw(p7, "1234567");
  expect_fail("short_7b", p7);

  const fs::path pz = root / "03_hdr0.safetensors";
  write_st_wire(pz, 0, "");
  expect_fail("hdr_len_0", pz);

  const fs::path pbig = root / "04_hdr_gt_64m.safetensors";
  write_st_wire(pbig, (std::uint64_t(64) << 20) + 8u, "{}");
  expect_fail("hdr_gt_64m", pbig);

  const fs::path pmax = root / "05_hdr_max.safetensors";
  write_st_wire(pmax, std::numeric_limits<std::uint64_t>::max(), "{}");
  expect_fail("hdr_u64_max", pmax);

  const fs::path ptrunc_h = root / "06_trunc_hdr.safetensors";
  write_st_wire(ptrunc_h, 128, R"({"a":{"dtype":"F32")");
  expect_fail("trunc_hdr", ptrunc_h);

  const fs::path ptrunc_b = root / "07_trunc_body.safetensors";
  const std::string h_f32_4 = R"({"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})";
  write_st_wire(ptrunc_b, h_f32_4.size(), h_f32_4, std::string(12, '\0'));
  expect_fail("trunc_body", ptrunc_b);

  const fs::path pdeep = root / "08_depth128.safetensors";
  std::string deep;
  for (int i = 0; i < 128; ++i) deep += "{\"a\":";
  deep += "1";
  for (int i = 0; i < 128; ++i) deep += "}";
  write_st_wire(pdeep, deep.size(), deep);
  expect_fail("depth_128_json", pdeep);

  const std::array<std::pair<const char*, std::string>, 20> hdr_cases = {{
      {"bad_json", "{not_json"},
      {"non_obj_arr", "[1,2,3]"},
      {"non_obj_str", "\"hello\""},
      {"non_obj_num", "42"},
      {"non_obj_null", "null"},
      {"meta_str", R"({"__metadata__":"bad"})"},
      {"meta_arr", R"({"__metadata__":[1,2]})"},
      {"meta_val_arr", R"({"__metadata__":{"k":[1,2]}})"},
      {"meta_val_obj", R"({"__metadata__":{"k":{"n":1}}})"},
      {"meta_val_null", R"({"__metadata__":{"k":null}})"},
      {"bad_dtype", R"({"a":{"dtype":"F128","shape":[1],"data_offsets":[0,16]}})"},
      {"num_dtype", R"({"a":{"dtype":32,"shape":[1],"data_offsets":[0,4]}})"},
      {"neg_shape", R"({"a":{"dtype":"F32","shape":[-1],"data_offsets":[0,4]}})"},
      {"i64_over", R"({"a":{"dtype":"I8","shape":[9223372036854775808],"data_offsets":[0,0]}})"},
      {"mul_over", R"({"a":{"dtype":"F32","shape":[4294967296,4294967296],"data_offsets":[0,0]}})"},
      {"begin_gt_end", R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[8,4]}})"},
      {"neg_offset", R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[-4,0]}})"},
      {"short_offsets", R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0]}})"},
      {"size_mismatch", R"({"a":{"dtype":"F32","shape":[4],"data_offsets":[0,8]}})"},
      {"dup_keys", R"({"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"a":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}})"},
  }};
  for (std::size_t i = 0; i < hdr_cases.size(); ++i) {
    const fs::path pf = root / ("hdr_" + std::to_string(i) + ".safetensors");
    write_st_wire(pf, hdr_cases[i].second.size(), hdr_cases[i].second, std::string(32, '\0'));
    expect_fail(hdr_cases[i].first, pf);
  }

  const std::array<std::pair<const char*, std::string>, 3> overlap_cases = {{
      {"overlap_partial",
       R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}})"},
      {"overlap_exact",
       R"({"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}})"},
      {"overlap_nested",
       R"({"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},"b":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}})"},
  }};
  for (std::size_t i = 0; i < overlap_cases.size(); ++i) {
    const fs::path pf = root / ("ov_" + std::to_string(i) + ".safetensors");
    write_st_wire(pf, overlap_cases[i].second.size(), overlap_cases[i].second, std::string(32, '\0'));
    expect_fail(overlap_cases[i].first, pf);
  }

  const std::array<const char*, 7> bad_shards = {
      "../escape.safetensors",
      "/etc/passwd.safetensors",
      "sub/../../escape.safetensors",
      "sub\\escape.safetensors",
      "C:escape.safetensors",
      "secret.txt\\u0000.safetensors",
      "missing_shard.safetensors",
  };
  for (std::size_t i = 0; i < bad_shards.size(); ++i) {
    const fs::path dir = root / ("idx_" + std::to_string(i));
    const fs::path idx = dir / "model.safetensors.index.json";
    check::write_text(idx, std::string(R"({"weight_map":{"w":")") + bad_shards[i] + R"("}})");
    expect_fail(std::string("index_") + bad_shards[i], idx);
  }

  const fs::path good = root / "valid_for_mul.safetensors";
  const float one = 1.0f;
  const std::array<std::pair<std::string, TensorView>, 1> good_views = {{
      {"w", TensorView{Dtype::f32, {1}, reinterpret_cast<const std::byte*>(&one), sizeof(float)}},
  }};
  write_safetensors(good, good_views);
  const Safetensors st(good);
  float dst = 0.0f;
  const std::string mul_err = error_of([&] {
    read_into(st, "w", &dst, (std::numeric_limits<std::size_t>::max() / 2u) + 1u);
  });
  require(!mul_err.empty(), "read_into overflow count must throw");
  ++cells;

  return cells;
}

int test_writer_unwind_matrix(const fs::path& root) {
  int cells = 0;
  const fs::path wdir = root / "writer";
  fs::create_directories(wdir);

  {
    const fs::path dst = wdir / "post_finish.safetensors";
    const std::array<TensorSpec, 1> specs = {{{"w", "F32", {1}, 4}}};
    SafetensorsStreamWriter w(dst, specs);
    const float val = 3.25f;
    w.write_host(&val, sizeof(val));
    w.finish();
    require(!error_of([&] { w.write_host(&val, sizeof(val)); }).empty(), "write_host(4) after finish must throw");
    ++cells;
    require(!error_of([&] { w.write_host(&val, 0); }).empty(), "write_host(0) after finish must throw");
    ++cells;
    require(count_tmp_files(wdir) == 0, "no tmp orphan after finish");
    const Safetensors back(dst);
    float got = 0.0f;
    read_into(back, "w", &got, 1);
    require(got == 3.25f, "finished file intact after post-finish write attempt");
  }

  {
    const fs::path dst = wdir / "null_ptr.safetensors";
    const std::array<TensorSpec, 1> specs = {{{"w", "F32", {1}, 4}}};
    {
      SafetensorsStreamWriter w(dst, specs);
      require(!error_of([&] { w.write_host(nullptr, 4); }).empty(), "write_host(nullptr, 4) must throw");
      ++cells;
    }
    require(!fs::exists(dst) && count_tmp_files(wdir) == 0, "null_ptr unwind leaves 0 tmp orphans");
  }

  {
    const fs::path dst = wdir / "dup_spec.safetensors";
    const std::array<TensorSpec, 2> specs = {{{"dup", "F32", {1}, 4}, {"dup", "F32", {1}, 4}}};
    require(!error_of([&] { SafetensorsStreamWriter w(dst, specs); }).empty(), "duplicate TensorSpec must throw");
    require(!fs::exists(dst) && count_tmp_files(wdir) == 0, "dup_spec leaves 0 tmp orphans");
    ++cells;
  }

  {
    const fs::path dst = wdir / "empty_name.safetensors";
    const std::array<TensorSpec, 1> specs = {{{"", "F32", {1}, 4}}};
    require(!error_of([&] { SafetensorsStreamWriter w(dst, specs); }).empty(), "empty TensorSpec name must throw");
    require(count_tmp_files(wdir) == 0, "empty_name leaves 0 tmp orphans");
    ++cells;
  }

  {
    const fs::path dst = wdir / "meta_name.safetensors";
    const std::array<TensorSpec, 1> specs = {{{"__metadata__", "F32", {1}, 4}}};
    require(!error_of([&] { SafetensorsStreamWriter w(dst, specs); }).empty(), "__metadata__ TensorSpec must throw");
    require(count_tmp_files(wdir) == 0, "meta_name leaves 0 tmp orphans");
    ++cells;
  }

  {
    const fs::path dst = wdir / "null_dtype.safetensors";
    const std::array<TensorSpec, 1> specs = {{{"w", nullptr, {1}, 4}}};
    require(!error_of([&] { SafetensorsStreamWriter w(dst, specs); }).empty(), "null dtype must throw");
    require(count_tmp_files(wdir) == 0, "null_dtype leaves 0 tmp orphans");
    ++cells;
  }

  {
    const fs::path dst = wdir / "u64_over.safetensors";
    const std::array<TensorSpec, 2> specs = {{
        {"a", "U8", {1}, std::numeric_limits<std::uint64_t>::max() - 2u},
        {"b", "U8", {8}, 8u},
    }};
    require(!error_of([&] { SafetensorsStreamWriter w(dst, specs); }).empty(), "offset overflow must throw");
    require(count_tmp_files(wdir) == 0, "u64_over leaves 0 tmp orphans");
    ++cells;
  }

  {
    const fs::path dst = wdir / "short_write.safetensors";
    const std::array<TensorSpec, 1> specs = {{{"w", "F32", {2}, 8}}};
    const float one = 1.0f;
    {
      SafetensorsStreamWriter w(dst, specs);
      w.write_host(&one, sizeof(one));
      require(!error_of([&] { w.finish(); }).empty(), "byte-short finish must throw");
      ++cells;
    }
    require(!fs::exists(dst) && count_tmp_files(wdir) == 0, "short_write unwind leaves 0 tmp orphans");
  }

  {
    const fs::path dst = wdir / "over_write.safetensors";
    const std::array<TensorSpec, 1> specs = {{{"w", "F32", {1}, 4}}};
    const std::array<float, 2> two = {1.0f, 2.0f};
    {
      SafetensorsStreamWriter w(dst, specs);
      w.write_host(two.data(), sizeof(two));
      require(!error_of([&] { w.finish(); }).empty(), "byte-over finish must throw");
      ++cells;
    }
    require(!fs::exists(dst) && count_tmp_files(wdir) == 0, "over_write unwind leaves 0 tmp orphans");
  }

  {
    const fs::path dst = wdir / "mid_throw.safetensors";
    const std::array<TensorSpec, 1> specs = {{{"w", "F32", {2}, 8}}};
    const float one = 1.0f;
    const std::string err = error_of([&] {
      SafetensorsStreamWriter w(dst, specs);
      w.write_host(&one, sizeof(one));
      throw std::runtime_error("mid_stream_abort");
    });
    require(err == "mid_stream_abort", "mid_throw propagated");
    require(!fs::exists(dst) && count_tmp_files(wdir) == 0, "mid_throw unwind leaves 0 tmp orphans");
    ++cells;
  }

  return cells;
}

int test_e4m3_256_oracle(const fs::path& root) {
  std::array<std::uint8_t, 256> codes{};
  for (int i = 0; i < 256; ++i) codes[static_cast<std::size_t>(i)] = static_cast<std::uint8_t>(i);
  const fs::path path = root / "e4m3_all_256.safetensors";
  const std::array<std::pair<std::string, TensorView>, 1> views = {{
      {"e4m3", TensorView{Dtype::f8_e4m3, {256}, reinterpret_cast<const std::byte*>(codes.data()), codes.size()}},
  }};
  write_safetensors(path, views);
  const Safetensors st(path);
  std::array<float, 256> got{};
  read_into(st, "e4m3", got.data(), got.size());

  int cells = 0;
  for (int i = 0; i < 256; ++i) {
    const std::uint8_t code = static_cast<std::uint8_t>(i);
    const float v = got[static_cast<std::size_t>(i)];
    const double want = oracle_e4m3(code);
    const bool want_neg = (code & 0x80u) != 0;
    if (std::isnan(want)) {
      require(std::isnan(v) && std::signbit(v) == want_neg, "e4m3 NaN mismatch at code " + std::to_string(i));
    } else if (want == 0.0) {
      require(v == 0.0f && std::signbit(v) == want_neg, "e4m3 signed zero mismatch at code " + std::to_string(i));
    } else {
      require(static_cast<double>(v) == want, "e4m3 value mismatch at code " + std::to_string(i));
    }
    ++cells;
  }
  require(got[0x7E] == 448.0f && got[0xFE] == -448.0f, "e4m3 max finite +/-448");
  require(std::isnan(got[0x7F]) && std::isnan(got[0xFF]), "e4m3 NaN sentinels 0x7F/0xFF");
  return cells;
}

int test_scalar_f64_matrix(const fs::path& root) {
  const float v_f32 = -3.75f;
  const std::uint16_t v_f16 = f16::from_f32(1.5f);
  const std::uint16_t v_bf16 = bf16::from_f32(-6.5f);
  const double v_f64 = 123456.125;
  const std::int16_t v_i16 = -1234;
  const std::uint16_t v_u16 = 54321u;
  const std::int32_t v_i32 = -9876543;
  const std::int64_t v_i64 = 9007199254740000LL;
  const std::int8_t v_i8 = -5;
  const std::uint8_t v_u8 = 7u;
  const std::uint8_t v_e4m3 = 0x38u;
  const std::array<float, 2> v_vec2 = {1.0f, 2.0f};

  std::vector<std::pair<std::string, TensorView>> views;
  auto add = [&](const std::string& name, Dtype dt, std::vector<std::int64_t> shape, const void* ptr, std::size_t n) {
    views.emplace_back(name, TensorView{dt, std::move(shape), static_cast<const std::byte*>(ptr), n});
  };
  for (int rank = 0; rank < 2; ++rank) {
    const std::string sfx = rank == 0 ? "_0d" : "_1d";
    const std::vector<std::int64_t> shp = rank == 0 ? std::vector<std::int64_t>{} : std::vector<std::int64_t>{1};
    add("f32" + sfx, Dtype::f32, shp, &v_f32, sizeof(v_f32));
    add("f16" + sfx, Dtype::f16, shp, &v_f16, sizeof(v_f16));
    add("bf16" + sfx, Dtype::bf16, shp, &v_bf16, sizeof(v_bf16));
    add("f64" + sfx, Dtype::f64, shp, &v_f64, sizeof(v_f64));
    add("i16" + sfx, Dtype::i16, shp, &v_i16, sizeof(v_i16));
    add("u16" + sfx, Dtype::u16, shp, &v_u16, sizeof(v_u16));
    add("i32" + sfx, Dtype::i32, shp, &v_i32, sizeof(v_i32));
    add("i64" + sfx, Dtype::i64, shp, &v_i64, sizeof(v_i64));
  }
  add("bad_i8", Dtype::i8, {1}, &v_i8, sizeof(v_i8));
  add("bad_u8", Dtype::u8, {1}, &v_u8, sizeof(v_u8));
  add("bad_e4m3", Dtype::f8_e4m3, {1}, &v_e4m3, sizeof(v_e4m3));
  add("bad_vec2", Dtype::f32, {2}, v_vec2.data(), sizeof(v_vec2));
  add("bad_mat11", Dtype::f32, {1, 1}, &v_f32, sizeof(v_f32));
  add("bad_empty", Dtype::f32, {0}, nullptr, 0);

  const fs::path path = root / "scalars.safetensors";
  write_safetensors(path, views);
  const Safetensors st(path);

  int cells = 0;
  const std::array<std::pair<const char*, double>, 8> expected = {{
      {"f32", -3.75},
      {"f16", 1.5},
      {"bf16", -6.5},
      {"f64", 123456.125},
      {"i16", -1234.0},
      {"u16", 54321.0},
      {"i32", -9876543.0},
      {"i64", 9007199254740000.0},
  }};
  for (const char* sfx : {"_0d", "_1d"}) {
    for (const auto& [base, want] : expected) {
      const std::string key = std::string(base) + sfx;
      const double got = read_scalar_f64(st, key);
      require(got == want, "read_scalar_f64 mismatch for " + key);
      ++cells;
    }
  }
  for (const char* bad : {"bad_i8", "bad_u8", "bad_e4m3", "bad_vec2", "bad_mat11", "bad_empty"}) {
    require(!error_of([&] { (void)read_scalar_f64(st, bad); }).empty(),
            std::string("read_scalar_f64 must reject ") + bad);
    ++cells;
  }

  std::uint16_t bf16_bits = 0;
  read_bf16_bits_into(st, "f32_1d", &bf16_bits, 1);
  require(bf16::to_f32(bf16_bits) == -3.75f, "read_bf16_bits_into from f32");
  ++cells;

  read_bf16_bits_into(st, "bad_e4m3", &bf16_bits, 1);
  require(bf16::to_f32(bf16_bits) == 1.0f, "read_bf16_bits_into from f8_e4m3");
  ++cells;

  std::uint16_t f16_bits = 0;
  read_f16_bits_into(st, "f32_1d", &f16_bits, 1);
  require(f16::to_f32(f16_bits) == -3.75f, "read_f16_bits_into from f32");
  ++cells;

  read_f16_bits_into(st, "bad_e4m3", &f16_bits, 1);
  require(f16::to_f32(f16_bits) == 1.0f, "read_f16_bits_into from f8_e4m3");
  ++cells;

  require(!error_of([&] { read_bf16_bits_into(st, "i32_1d", &bf16_bits, 1); }).empty(),
          "read_bf16_bits_into must reject i32");
  ++cells;

  require(!error_of([&] { read_f16_bits_into(st, "i32_1d", &f16_bits, 1); }).empty(),
          "read_f16_bits_into must reject i32");
  ++cells;

  return cells;
}

}  // namespace

int main() {
  return check::run("safetensors_adversarial", [] {
    const check::ScratchDir tmp("safetensors_adversarial");
    const int c_parse = test_corrupt_parser_matrix(tmp.dir / "parse");
    const int c_write = test_writer_unwind_matrix(tmp.dir / "write");
    const int c_e4m3 = test_e4m3_256_oracle(tmp.dir / "e4m3");
    const int c_scalar = test_scalar_f64_matrix(tmp.dir / "scalar");
    const int total = c_parse + c_write + c_e4m3 + c_scalar;
    std::printf("PASS safetensors_adversarial: %d cells (parse=%d writer=%d e4m3=%d scalar=%d)\n",
                total, c_parse, c_write, c_e4m3, c_scalar);
  });
}
