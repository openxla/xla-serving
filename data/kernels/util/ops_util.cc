/* Copyright 2015 The TensorFlow Authors. All Rights Reserved.
Copyright 2026 Google LLC. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "data/kernels/util/ops_util.h"  // from @xla_serving

#include <algorithm>
#include <string>

#include "absl/status/status.h"  // from @abseil-cpp
#include "absl/strings/ascii.h"  // from @abseil-cpp

namespace xla_serving::data::kernel {

absl::Status GetBroadcastSize(const int index, const int in_size,
                              const int ksize, const int stride,
                              const int pad_size, int* bindex, int* bsize) {
  // Cannot have index beyond the input size.
  if (index * stride > in_size) {
    return absl::InvalidArgumentError(
        "index * stride must be less than or equal to input size");
  }
  *bindex = index * stride;
  *bsize = ksize;
  if (*bindex < pad_size) {
    // If the current index is in the padding area, start broadcast from index
    // 0 with broadcast size reduced by padding size.
    *bsize = ksize + *bindex - pad_size;
    *bindex = 0;
  } else {
    // Otherwise, start broadcast from current index reduced by padding size.
    *bindex -= pad_size;
  }
  if (*bindex + ksize > in_size) {
    *bsize = std::min((in_size - *bindex), ksize);
  }
  return absl::OkStatus();
}

std::string SanitizeThreadSuffix(std::string suffix) {
  std::string clean;
  for (int i = 0; i < suffix.size(); ++i) {
    const char ch = suffix[i];
    if (absl::ascii_isalnum(ch) || ch == '_' || ch == '-') {
      clean += ch;
    } else {
      clean += '_';
    }
  }
  return clean;
}

}  // namespace xla_serving::data::kernel
