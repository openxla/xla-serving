load("@pybind11_bazel//:build_defs.bzl", "pybind_extension")
load("@rules_cc//cc:cc_library.bzl", "cc_library")

package_group(
    name = "kernel_users",
    packages = [
        "//runtime/tensorflow/...",
    ],
)

cc_library(
    name = "builtin_tensorflow_kernel",
    srcs = ["builtin_tensorflow_kernel.cc"],
    hdrs = ["builtin_tensorflow_kernel.h"],
    deps = [
        ":tf_saved_model_function_runner_op",
        "@abseil-cpp//absl/status",
        "@xla//xla/tsl/platform:errors",
        "@xla_serving//runtime/kernel",
    ],
)

# Custom self-contained RegexSplitWithOffsets op for OSS builds.
# In Google3, this is NOT linked into init_lib_tensorflow to avoid duplicate
# REGISTER_OP collisions with canonical //third_party/tensorflow_text ops.
# Copybara adds this dep to init_lib_tensorflow during OSS export.
#
# TODO: Figure out how to link the required tensorflow-text
# kernels in OSS without copying or maintaining duplicate kernel
# implementations ourselves.
cc_library(
    name = "regex_split_op",
    srcs = ["regex_split_op.cc"],
    deps = [
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings:string_view",
        "@org_tensorflow//tensorflow/core:framework",
        "@org_tensorflow//tensorflow/core:framework_lite",
        "@org_tensorflow//tensorflow/core/platform:errors",
        "@re2",
        "@xla//xla/tsl/platform:errors",
    ],
    alwayslink = 1,
)

cc_library(
    name = "init_lib_tensorflow",
    srcs = ["init_lib_tensorflow.cc"],
    visibility = [":kernel_users"],
    deps = [
        ":builtin_tensorflow_kernel",
        ":regex_split_op",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/log:check",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings",
        "@org_tensorflow//tensorflow/core/platform:env",
        "@org_tensorflow//tensorflow/core/platform:path",
        "@xla_serving//runtime/kernel",
    ],
    alwayslink = 1,
)

cc_library(
    name = "kernel_builder_constants",
    hdrs = ["kernel_builder_constants.h"],
    visibility = [":kernel_users"],
    deps = ["@abseil-cpp//absl/strings:string_view"],
)

cc_library(
    name = "tf_saved_model_function_runner_op",
    srcs = ["tf_saved_model_function_runner_op.cc"],
    hdrs = ["tf_saved_model_function_runner_op.h"],
    deps = [
        ":kernel_builder_constants",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/log",
        "@abseil-cpp//absl/memory",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/time",
        "@abseil-cpp//absl/types:span",
        "@org_tensorflow//tensorflow/core:framework",
        "@org_tensorflow//tensorflow/core/tfrt/saved_model:saved_model_cpu",
        "@tsl//tsl/profiler/lib:traceme",
        "@tsl//tsl/profiler/lib:traceme_encode",
        "@xla//xla/tsl/platform:errors",
        "@xla//xla/tsl/platform:statusor",
        "@xla_serving//runtime/core:flat_signature",
        "@xla_serving//runtime/core:host_buffer",
        "@xla_serving//runtime/core:value",
        "@xla_serving//runtime/core:value_utils",
        "@xla_serving//runtime/interpreter:context",
        "@xla_serving//runtime/kernel",
        "@xla_serving//runtime/kernel:kernel_builder_context",
        "@xla_serving//runtime/kernel:kernel_io_data_type",
        "@xla_serving//runtime/tensorflow:tf_saved_model_runner",
        "@xla_serving//runtime/tensorflow/utils:tf_to_host_buffer",
    ],
)
