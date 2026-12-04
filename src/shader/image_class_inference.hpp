#pragma once

#include "shader/ir.hpp"
#include "shader/resource_tracker.hpp"

namespace ame::shader
{
    // The image bindings among imageClassBindings(plan) whose texels the program only treats as integers: loaded
    // channels feed integer or bitwise ALU ops (or image and memory addresses) and nothing else, stored channels come
    // from integer ops or integer constants. Anything else (float math, values crossing into exports, memory or lane
    // ops, D16 accesses, stores of values whose producer is not visible) leaves the binding float, as before.
    // u32 unless signed ops (v_bfe_i32, v_ashrrev_i32, signed compares and conversions) outnumber unsigned ones.
    //
    // The class is only a declaration: the runtime views every 8/16-bit image in the class its format needs and
    // translates a variant when that disagrees (applyImageClasses), so a wrong guess costs a variant, not results.
    ImageClasses inferImageClasses(const ir::Program& program, const ResourcePlan& plan);

    // `base` with the bindings named in `overrides` (any class, f32 included) set to the override's class.
    ImageClasses overrideImageClasses(const ImageClasses& base, const ImageClasses& overrides) noexcept;
} // namespace ame::shader
