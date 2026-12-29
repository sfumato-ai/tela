#pragma once

#include "core/os.h"
#include "core/parse.h"

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tela::test {

enum class OracleKind : std::uint8_t {
  fp64_oracle,
  zero_ulp,
  state_conservation,
  roundtrip,
  golden_wire,
};

enum class RejectionKind : std::uint8_t {
  exception,
  http_status,
  exit_code,
  perf_note,
};

constexpr std::string_view name_of(OracleKind kind) noexcept {
  switch (kind) {
    case OracleKind::fp64_oracle: return "fp64_oracle";
    case OracleKind::zero_ulp: return "zero_ulp";
    case OracleKind::state_conservation: return "state_conservation";
    case OracleKind::roundtrip: return "roundtrip";
    case OracleKind::golden_wire: return "golden_wire";
  }
  return "state_conservation";
}

constexpr std::string_view name_of(RejectionKind kind) noexcept {
  switch (kind) {
    case RejectionKind::exception: return "exception";
    case RejectionKind::http_status: return "http_status";
    case RejectionKind::exit_code: return "exit_code";
    case RejectionKind::perf_note: return "perf_note";
  }
  return "exception";
}

class MatrixLedger {
 public:
  explicit MatrixLedger(std::string_view test_name) : test_name_(sanitize_name(test_name)) {
    const std::string raw = tela::os::env_var("TELA_MATRIX_LEDGER_DIR");
    if (!raw.empty()) {
      dir_ = tela::parse::path_from_utf8(raw);
      enabled_ = true;
    }
  }

  ~MatrixLedger() noexcept {
    try {
      flush();
    } catch (...) {
    }
  }

  MatrixLedger(const MatrixLedger&) = delete;
  MatrixLedger& operator=(const MatrixLedger&) = delete;

  bool enabled() const noexcept { return enabled_; }
  int recorded_count() const noexcept { return recorded_; }

  void record_positive(std::string_view axis, std::string_view item, std::string_view cell,
                       std::string_view oracle_kind, int assertions_passed = 1) {
    if (assertions_passed < 1) {
      throw std::invalid_argument("MatrixLedger::record_positive: assertions_passed must be >= 1");
    }
    record_line(axis, item, cell, "positive", "oracle_kind", oracle_kind, assertions_passed);
  }

  void record_positive(std::string_view axis, std::string_view item, std::string_view cell,
                       OracleKind oracle, int assertions_passed = 1) {
    record_positive(axis, item, cell, name_of(oracle), assertions_passed);
  }

  void record_negative(std::string_view axis, std::string_view item, std::string_view cell,
                       std::string_view rejection_kind, int assertions_passed = 1) {
    if (assertions_passed < 1) {
      throw std::invalid_argument("MatrixLedger::record_negative: assertions_passed must be >= 1");
    }
    record_line(axis, item, cell, "negative", "rejection_kind", rejection_kind, assertions_passed);
  }

  void record_negative(std::string_view axis, std::string_view item, std::string_view cell,
                       RejectionKind rejection, int assertions_passed = 1) {
    record_negative(axis, item, cell, name_of(rejection), assertions_passed);
  }

  void flush() {
    if (!enabled_) return;
    std::vector<std::string> pending;
    {
      std::lock_guard lock(mu_);
      if (lines_.empty()) return;
      pending.swap(lines_);
    }
    std::error_code ec;
    std::filesystem::create_directories(dir_, ec);
    const std::string fname = test_name_ + "." + std::to_string(tela::os::process_id()) + ".jsonl";
    const std::filesystem::path out_path = dir_ / fname;
    std::ofstream out(out_path, std::ios::binary | std::ios::app);
    if (!out.good()) {
      throw std::runtime_error("MatrixLedger: failed to open " + tela::parse::utf8_from_path(out_path));
    }
    for (const std::string& line : pending) {
      out.write(line.data(), static_cast<std::streamsize>(line.size()));
    }
    out.flush();
    if (!out.good()) {
      throw std::runtime_error("MatrixLedger: write failed for " + tela::parse::utf8_from_path(out_path));
    }
  }

 private:
  static std::string sanitize_name(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    for (char ch : raw) {
      const unsigned char uc = static_cast<unsigned char>(ch);
      const bool ok = std::isalnum(uc) != 0 || ch == '_' || ch == '.' || ch == '-';
      out.push_back(ok ? ch : '_');
    }
    return out.empty() ? std::string("unknown_test") : out;
  }

  static void append_json_str(std::string& out, std::string_view text) {
    out.push_back('"');
    for (unsigned char ch : text) {
      switch (ch) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
          if (ch < 0x20u) {
            char buf[7];
            std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(ch));
            out += buf;
          } else {
            out.push_back(static_cast<char>(ch));
          }
          break;
      }
    }
    out.push_back('"');
  }

  void record_line(std::string_view axis, std::string_view item, std::string_view cell,
                   std::string_view mode, std::string_view proof_key, std::string_view proof_val,
                   int assertions_passed) {
    std::lock_guard lock(mu_);
    ++recorded_;
    if (!enabled_) return;
    std::string line = "{\"assertions_passed\":";
    line += std::to_string(assertions_passed);
    line += ",\"axis\":";
    append_json_str(line, axis);
    line += ",\"cell\":";
    append_json_str(line, cell);
    line += ",\"item\":";
    append_json_str(line, item);
    line += ",\"mode\":";
    append_json_str(line, mode);
    line += ",";
    append_json_str(line, proof_key);
    line += ":";
    append_json_str(line, proof_val);
    line += "}\n";
    lines_.push_back(std::move(line));
  }

  std::string test_name_;
  std::filesystem::path dir_;
  bool enabled_ = false;
  std::mutex mu_;
  std::vector<std::string> lines_;
  int recorded_ = 0;
};

}  // namespace tela::test
