#include "common/test_support.h"
#include "core/function_ref.h"

#include <cstdio>
#include <functional>
#include <type_traits>

namespace {

using tela::FunctionRef;
using check::require;

static_assert(std::is_trivially_copyable_v<FunctionRef<int(int)>>);
static_assert(sizeof(FunctionRef<int(int)>) == 2 * sizeof(void*));
static_assert(std::is_trivially_copyable_v<FunctionRef<void(int&)>>);
static_assert(sizeof(FunctionRef<void(int&)>) == 2 * sizeof(void*));

struct CapturingRvalue {
  int bias = 0;
  int operator()(int x) const { return x + bias; }
};
static_assert(!std::is_constructible_v<FunctionRef<int(int)>, CapturingRvalue>);
static_assert(!std::is_constructible_v<FunctionRef<int(int)>, CapturingRvalue&&>);
static_assert(std::is_constructible_v<FunctionRef<int(int)>, CapturingRvalue&>);
static_assert(std::is_constructible_v<FunctionRef<int(int)>, const CapturingRvalue&>);

int add_ten(int x) { return x + 10; }
void bump_ref(int& x) { x += 7; }

int invoke_ref(FunctionRef<int(int)> fn, int x) { return fn ? fn(x) : -1; }

void test_null_and_fn_ptr() {
  constexpr FunctionRef<int(int)> empty_default{};
  constexpr FunctionRef<int(int)> empty_null{nullptr};
  static_assert(!static_cast<bool>(empty_default));
  static_assert(empty_default == nullptr);
  static_assert(!static_cast<bool>(empty_null));
  static_assert(empty_null == nullptr);

  int (*null_fn)(int) = nullptr;
  const FunctionRef<int(int)> from_null_fn{null_fn};
  require(!static_cast<bool>(from_null_fn) && from_null_fn == nullptr, "null fn ptr must produce null FunctionRef");
  require(invoke_ref(from_null_fn, 5) == -1, "null FunctionRef sentinel");

  const FunctionRef<int(int)> from_fn{&add_ten};
  require(static_cast<bool>(from_fn) && !(from_fn == nullptr), "non-null fn ptr");
  require(invoke_ref(from_fn, 5) == 15, "fn ptr forwarding");

  FunctionRef<void(int&)> void_fn{&bump_ref};
  int v = 3;
  void_fn(v);
  require(v == 10, "void return + reference arg");
}

void test_lvalue_lambdas_and_functors() {
  int acc = 0;
  auto mut_lam = [&](int delta) -> int {
    acc += delta;
    return acc;
  };
  const FunctionRef<int(int)> r_mut{mut_lam};
  static_assert(!std::is_constructible_v<FunctionRef<int(int)>, decltype(mut_lam)>);
  require(r_mut(4) == 4 && r_mut(6) == 10 && acc == 10, "mutable lvalue lambda");

  const CapturingRvalue cf{42};
  const FunctionRef<int(int)> r_const{cf};
  require(r_const(8) == 50, "const functor");

  FunctionRef<int(int)> copy = r_const;
  require(copy(1) == 43, "trivially copyable copy");
}

void test_std_function_interop() {
  std::function<int(int)> empty_sf;
  const FunctionRef<int(int)> r_empty{empty_sf};
  require(!static_cast<bool>(r_empty) && r_empty == nullptr, "empty std::function must map to null FunctionRef");

  int factor = 3;
  std::function<int(int)> active_sf = [factor](int x) { return x * factor; };
  const FunctionRef<int(int)> r_active{active_sf};
  require(static_cast<bool>(r_active), "non-empty std::function must be truthy");
  require(r_active(9) == 27, "non-empty std::function forwarding");

  const std::function<int(int)> const_empty_sf;
  const FunctionRef<int(int)> r_const_empty{const_empty_sf};
  require(!static_cast<bool>(r_const_empty), "const empty std::function maps to null");
}

}  // namespace

int main() {
  test_null_and_fn_ptr();
  test_lvalue_lambdas_and_functors();
  test_std_function_interop();
  std::printf("[PASS] core_function_ref\n");
  return 0;
}
