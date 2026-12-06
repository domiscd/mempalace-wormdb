//! MemPalace domain for WormDB: the engine module composed with one external
//! domain package into its own server binary (WormWire over TCP).

const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const engine_kernel = b.option(
        bool,
        "engine-kernel",
        "Score with the engine's vector.distance.dot instead of the domain's kernel",
    ) orelse false;
    const options = b.addOptions();
    options.addOption(bool, "engine_kernel", engine_kernel);
    const options_mod = options.createModule();

    const wormdb_dep = b.dependency("wormdb", .{ .target = target, .optimize = optimize });
    const wormdb_mod = wormdb_dep.module("wormdb");

    const domain_mod = b.addModule("mempalace_domain", .{
        .root_source_file = b.path("src/domain.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "wormdb", .module = wormdb_mod },
            .{ .name = "build_options", .module = options_mod },
        },
    });

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "wormdb", .module = wormdb_mod },
            .{ .name = "mempalace_domain", .module = domain_mod },
        },
    });
    const exe = b.addExecutable(.{ .name = "mempalace-wormdb", .root_module = exe_mod });
    b.installArtifact(exe);

    const test_mod = b.createModule(.{
        .root_source_file = b.path("src/domain.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "wormdb", .module = wormdb_mod },
            .{ .name = "build_options", .module = options_mod },
        },
    });
    const unit_tests = b.addTest(.{ .root_module = test_mod });
    const test_step = b.step("test", "Run the domain's unit tests");
    test_step.dependOn(&b.addRunArtifact(unit_tests).step);
}
