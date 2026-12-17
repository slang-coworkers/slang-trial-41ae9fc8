#pragma once

namespace Slang
{

struct IRModule;

/// Lower copy-logical operations to simpler IR.
void lowerCopyLogical(IRModule* module);

/// Lower each `BuiltinCast` between two array types inside a function to an element-wise
/// copy that casts each element, as a loop when the array is long or its length is not a
/// literal.
void lowerArrayBuiltinCasts(IRModule* module);

} // namespace Slang
