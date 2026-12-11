load("@com_google_protobuf//bazel:cc_proto_library.bzl", "cc_proto_library")
load("@com_google_protobuf//bazel:py_proto_library.bzl", "py_proto_library")
load("@pybind11_bazel//:build_defs.bzl", "pybind_extension", "pybind_library")
load("@rules_cc//cc:defs.bzl", "cc_library", "cc_test")
load("@rules_proto//proto:defs.bzl", "proto_library")
load("@xla_serving//data/processor/python:build_defs.bzl", "transform_pybind_library")

package(default_visibility = ["//visibility:public"])

proto_library(
    name = "bucket_pad_transform_proto",
    srcs = ["bucket_pad_transform.proto"],
    deps = [
        "@xla_serving//data/processor/cc/utils:default_value_proto",
    ],
)

cc_proto_library(
    name = "bucket_pad_transform_cc_proto",
    deps = [":bucket_pad_transform_proto"],
)

py_proto_library(
    name = "bucket_pad_transform_py_pb2",
    deps = [":bucket_pad_transform_proto"],
)

cc_library(
    name = "bucket_pad_transform",
    srcs = ["bucket_pad_transform.cc"],
    hdrs = ["bucket_pad_transform.h"],
    defines = ["ABSL_DEFINE_UNQUALIFIED_STATUS_MACROS"],
    deps = [
        ":bucket_pad_transform_cc_proto",
        "@abseil-cpp//absl/base",
        "@abseil-cpp//absl/memory",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_macros",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings",
        "@abseil-cpp//absl/strings:str_format",
        "@abseil-cpp//absl/types:span",
        "@xla//xla/python/ifrt",
        "@xla//xla/tsl/lib/monitoring:counter",
        "@xla//xla/tsl/lib/monitoring:sampler",
        "@xla_serving//data/kernels/util:shape_utils",
        "@xla_serving//data/processor/cc/api:registry",
        "@xla_serving//data/processor/cc/api:shape",
        "@xla_serving//data/processor/cc/api:transform_context",
        "@xla_serving//data/processor/cc/api:type_info",
        "@xla_serving//data/processor/cc/core:transform",
        "@xla_serving//data/processor/cc/utils:default_value_cc_proto",
        "@xla_serving//data/processor/cc/utils:default_value_utils",
        "@xla_serving//data/processor/proto:transform_config_cc_proto",
        "@xla_serving//runtime/core:host_buffer",
    ],
    alwayslink = 1,
)

pybind_library(
    name = "bucket_pad_transform_pybind_ext",
    hdrs = ["bucket_pad_transform_pybind_ext.h"],
    deps = [
        ":bucket_pad_transform",
        "@abseil-cpp//absl/status",
        "@pybind11_abseil//pybind11_abseil:status_casters",
        "@pybind11_protobuf//pybind11_protobuf:native_proto_caster",
        "@xla_serving//data/processor/cc/api:transform_context",
        "@xla_serving//data/processor/cc/core:transform",
        "@xla_serving//data/processor/cc/utils:default_value_cc_proto",
        "@xla_serving//data/processor/python:transform_pybind",
    ],
)

transform_pybind_library(
    name = "bucket_pad_transform_pybind",
    srcs = ["bucket_pad_transform.cc"],
    hdrs = [
        "bucket_pad_transform.h",
        "bucket_pad_transform_pybind_ext.h",
    ],
    dynamic_deps = ["@xla_serving//data:xla_serving_data_core"],
    generate_wrappers = True,
    linkopts = ["-Wl,-rpath,$$ORIGIN/..:$$ORIGIN/../.."],
    deps = [
        ":bucket_pad_transform",
        ":bucket_pad_transform_pybind_ext",
    ],
)

cc_test(
    name = "bucket_pad_transform_test",
    srcs = ["bucket_pad_transform_test.cc"],
    defines = [
        "ABSL_DEFINE_UNQUALIFIED_STATUS_MACROS",
        "ABSL_DEFINE_UNQUALIFIED_STATUS_TESTING_MACROS",
    ],
    deps = [
        ":bucket_pad_transform",
        ":bucket_pad_transform_cc_proto",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:status_matchers",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/types:span",
        "@googletest//:gtest_main",
        "@xla//xla/python/ifrt",
        "@xla//xla/tsl/lib/monitoring:cell_reader",
        "@xla//xla/tsl/lib/monitoring:test_utils",
        "@xla_serving//data/processor/cc/api:shape",
        "@xla_serving//data/processor/cc/api:transform_context",
        "@xla_serving//data/processor/cc/api:value",
        "@xla_serving//data/processor/cc/core:transform",
        "@xla_serving//data/processor/cc/utils:default_value_cc_proto",
        "@xla_serving//data/processor/proto:transform_config_cc_proto",
        "@xla_serving//data/test_utils:shape",
        "@xla_serving//data/test_utils:status_macros",
        "@xla_serving//runtime/core:host_buffer",
    ],
)
