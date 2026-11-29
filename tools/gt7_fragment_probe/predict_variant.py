"""Predict an offline two-sample fragment module from three known modules.

Supply a reference baseline, its recorded two-sample variant and the target
baseline. Compare the output with an independent capture before using it.
The output is a candidate SPIR-V module, not a native Vulkan pipeline.
"""
import argparse
from collections import Counter
from pathlib import Path
import re

from material_family import decode, encode, family, only, pack, validate


def literal_text(words):
    return pack(words).split(b'\0', 1)[0]


def program_name(instructions):
    return only((args for op, args in instructions if op == 7
                 and re.fullmatch(rb'0x[0-9a-fA-F]{1,16}', literal_text(args[1:]))),
                'program name string')


def interpolation_counts(instructions):
    glsl = only((args[0] for op, args in instructions if op == 11
                 and literal_text(args[1:]) == b'GLSL.std.450'), 'GLSL import')
    return Counter(args[3] for op, args in instructions if op == 12
                   and args[2] == glsl and args[3] in (77, 78))


def predict(reference_base, reference_variant, target_base):
    # Check both complete baselines differ by one FP32 constant, used only
    # in a scalar multiply. The subsequent checks use no target variant.
    _, (original, replacement), _ = family(reference_base, target_base)
    head, variant = decode(reference_variant, keep_debug=True)
    validate(reference_variant)
    _, base = decode(reference_base, keep_debug=True)
    _, target = decode(target_base, keep_debug=True)
    old_name, new_name = program_name(base), program_name(target)
    variant_name = program_name(variant)
    if old_name[1:] == new_name[1:] or variant_name[1:] != old_name[1:]:
        raise ValueError('Donor or target program name mismatch')
    samples = interpolation_counts(base)
    if (not samples[77] or samples[78] or interpolation_counts(target) != samples
            or interpolation_counts(variant) != Counter({78: samples[77]})):
        raise ValueError('Unsupported interpolation change')

    # Inserting sample-table reads can renumber every subsequent SPIR-V ID.
    # Match the type and value and check the unique use again in the variant.
    f32 = only((args[0] for op, args in variant if op == 22 and args[1:] == (32,)), 'FP32 type')
    scalar = only((args for op, args in variant if op == 43 and len(args) == 3
                   and args[0] == f32 and args[2] == original), 'variant literal')
    predicted = []
    for op, args in variant:
        if op == 43 and args == scalar:
            args = (*args[:2], replacement)
        elif op == 7 and args == variant_name:
            args = (args[0], *new_name[1:])
        predicted.append((op, args))
    result = encode(head, predicted)
    _, values, _ = family(reference_variant, result)
    if values != (original, replacement):
        raise ValueError('Variant material parameter mismatch')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('reference_base', 'reference_variant', 'target_base', 'output'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    candidate = predict(args.reference_base.read_bytes(), args.reference_variant.read_bytes(),
                        args.target_base.read_bytes())
    with args.output.open('xb') as out:
        out.write(candidate)
