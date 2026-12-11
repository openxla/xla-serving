// Copyright 2026 Google LLC. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef XLA_SERVING_DATA_KERNELS_API_H_
#define XLA_SERVING_DATA_KERNELS_API_H_

#include "data/processor/cc/api/shape.h"  // from @xla_serving  // IWYU pragma: export
#include "data/processor/cc/api/transform_context.h"  // from @xla_serving  // IWYU pragma: export
#include "data/processor/cc/api/type_info.h"  // from @xla_serving  // IWYU pragma: export
#include "data/processor/cc/api/value.h"  // from @xla_serving  // IWYU pragma: export

#ifndef ND_EXPORT_SYMBOL
#if defined(__GNUC__) || defined(__clang__)
#define ND_EXPORT_SYMBOL __attribute__((visibility("default")))
#else
#define ND_EXPORT_SYMBOL
#endif
#endif

namespace xla_serving::data::kernel {

// This header exports shape.h, transform_context.h, type_info.h and value.h.
// Kernels refer to the neptune transform API through this alias, e.g.
// `api::Dim`, `api::PartialShape`, `api::HostBufferSpec` and `api::Value`.
// Other neptune api headers, such as registry.h, still need their own include.
// NOLINTNEXTLINE(misc-unused-alias-decls)
namespace api = ::xla_serving::data::composite::api;

}  // namespace xla_serving::data::kernel

#endif  // XLA_SERVING_DATA_KERNELS_API_H_
