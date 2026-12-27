# 缺陷登记：shared ledger gate 锁升级违规（cannot upgrade shared ledger gate）

日期：2026-12-27 · 状态：修复中（随 PR 提交）

## 现象

带参考图的图片请求（`POST /v1/images/edits` 等）稳定返回 400：
`cannot upgrade shared ledger gate`（`admission.cpp` GateGuard 构造函数抛 `std::logic_error`）。
与参考图分辨率/文件大小无关；无参考图的纯生成正常。gdb 在 0.6.1 引擎上复现并抓到完整调用栈。

## 根因

`apps/tela/serve/http.cpp` 的 `execute_render` 在 `Ledger::Grant::back(acquire)` 回调内加载参考图
（`load_render_refs → read_picture → read_rgb → gpu::require_host_memory → cuda::refresh_host_memory
→ Ledger::refresh`）。`back()` 回调期间持有**共享门**，回调内请求**排他门**构成读→写升级，
触发 GateGuard 不变量 throw。`est_ref_bytes > 0`（即有参考图）才走该嵌套路径。

## 修复设计（系统性：允许同线程锁升级）

原不变量"拒绝升级以避免死锁"（由 `test_scoped_verify_opaque_isolation_and_gate_upgrade` 钉住）
改为**允许同线程 shared→exclusive 升级**，且证明无死锁环：

- 构造时若本线程已在 `shared_` 中且请求排他门：先**摘除自己的共享记录**，再按原谓词等待排他门
  （本线程不再是共享持有者，等待条件不会被自身阻塞；其他共享/排他持有者均为有限工作，可排空）；
- 析构时该升级守卫释放排他门后**临时恢复**共享持有，外层 `back()` 的共享保护语义保持不变；
- 跨线程升级仍由原等待谓词禁止；
- 测试同步改为钉住新语义：升级成功、`back()` 干净提交（pending 取消、owned 记账）、账本健康。

## 验证

- 复现脚本（`.71`，RTX 2080 Ti）：修复前带参考图稳定 400；修复后带参考图与无参考图均 200 成功归档。
- CPU 测试：`core_admission` 更新后的 gate-upgrade 用例 + 8-worker epoch 风暴用例。