#pragma once

#include <concepts>
#include <cstddef>
#include <functional>
#include <memory>
#include <type_traits>
#include <utility>

namespace tela {

template <class Signature>
class FunctionRef;

namespace detail {

template <class T>
inline constexpr bool k_is_function_ref = false;

template <class R, class... Args>
inline constexpr bool k_is_function_ref<FunctionRef<R(Args...)>> = true;

template <class T>
inline constexpr bool k_is_std_function = false;

template <class Sig>
inline constexpr bool k_is_std_function<std::function<Sig>> = true;

}  // namespace detail

template <class R, class... Args>
class FunctionRef<R(Args...)> {
 public:
  constexpr FunctionRef() noexcept = default;
  constexpr FunctionRef(std::nullptr_t) noexcept {}
  constexpr FunctionRef(const FunctionRef&) noexcept = default;
  constexpr FunctionRef& operator=(const FunctionRef&) noexcept = default;

  FunctionRef(R (*fn)(Args...)) noexcept {
    if (fn != nullptr) {
      storage_.fn = reinterpret_cast<void (*)()>(fn);
      call_ = [](Storage s, Args... args) -> R {
        if constexpr (std::is_void_v<R>) {
          reinterpret_cast<R (*)(Args...)>(s.fn)(std::forward<Args>(args)...);
        } else {
          return reinterpret_cast<R (*)(Args...)>(s.fn)(std::forward<Args>(args)...);
        }
      };
    }
  }

  template <class F>
    requires(!detail::k_is_function_ref<std::remove_cvref_t<F>> && !std::is_pointer_v<std::remove_cvref_t<F>> &&
             !std::is_function_v<std::remove_cvref_t<F>> && std::is_invocable_r_v<R, F&, Args...>)
  FunctionRef(F& fn) noexcept {
    if constexpr (detail::k_is_std_function<std::remove_cvref_t<F>>) {
      if (!fn) return;
    }
    storage_.obj = const_cast<void*>(static_cast<const void*>(std::addressof(fn)));
    call_ = [](Storage s, Args... args) -> R {
      if constexpr (std::is_void_v<R>) {
        std::invoke(*static_cast<F*>(s.obj), std::forward<Args>(args)...);
      } else {
        return std::invoke(*static_cast<F*>(s.obj), std::forward<Args>(args)...);
      }
    };
  }

  template <class F>
    requires(!detail::k_is_function_ref<std::remove_cvref_t<F>> && !std::is_pointer_v<std::remove_cvref_t<F>> &&
             !std::is_function_v<std::remove_cvref_t<F>> && !std::convertible_to<F, R (*)(Args...)>)
  FunctionRef(const F&&) = delete;

  constexpr explicit operator bool() const noexcept { return call_ != nullptr; }
  constexpr bool operator==(std::nullptr_t) const noexcept { return call_ == nullptr; }

  R operator()(Args... args) const { return call_(storage_, std::forward<Args>(args)...); }

 private:
  union Storage {
    void* obj = nullptr;
    void (*fn)();
  };

  Storage storage_{};
  R (*call_)(Storage, Args...) = nullptr;
};

static_assert(std::is_trivially_copyable_v<FunctionRef<void()>>);
static_assert(sizeof(FunctionRef<void()>) == 2 * sizeof(void*));

}  // namespace tela
