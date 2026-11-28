#pragma once

// ── optimizer.hpp — 优化器（按需加载薄转发头）─────────────────────────────
//
// 与 `nn.hpp` 的关系：`nn.hpp` 是唯一聚合头，本头只转发 `compute_optimizer.hpp`。
// 详见 `engine.hpp` 头注释（整洁性入口、不省 parse）。
//
// 提供：`Optimizer` 基类 + `create_optimizer(name, engine, params, grads, lr, wd)`。
// name 的合法集合**不在文档里复述**：唯一真源是 compute_optimizer.hpp 的
// `kOptimizerTable`，运行期取名单用 `nn::optimizer_names(sep)`、校验用
// `nn::find_optimizer(name)`（CLI/GUI/审计全部查表，RV-04）。
// 用法：
//     #include <neuralnet.cpp/optimizer.hpp>
//     auto opt = EX_UNWRAP(nn::create_optimizer("adamw", engine,
//                 model.parameters(), model.param_gradients(), /*lr=*/1e-4f, /*wd=*/0.01f));

#include "compute_optimizer.hpp"
