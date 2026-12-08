"""Keep learned Mochi draft layers in BF16 with the pinned V2 runner's shared cache layout."""

import json
import sys
from pathlib import Path


def _spec_config(argv):
    """The pinned parser appends dotted config as a new JSON option after every full option."""
    full, dotted = {}, {}
    full_index = dtype_index = None
    has_dotted = False
    for i, arg in enumerate(argv):
        flag, equals, value = arg.partition('=')
        option, dot, field = flag.partition('.')
        if option.replace('_', '-') != '--speculative-config':
            continue
        index = i if equals else i + 1
        raw = value if equals else argv[index]
        if not dot:
            full, full_index = json.loads(raw) or {}, index
            continue
        has_dotted = True
        if field in ('method', 'model', 'kv_cache_dtype'):
            try:
                dotted[field] = json.loads(raw)
            except json.JSONDecodeError:
                dotted[field] = raw
            if field == 'kv_cache_dtype':
                dtype_index = index
    return (dotted, dtype_index, True) if has_dotted else (full, full_index, False)


def draft_server_args(argv, checkpoint):
    """Extend the effective target KV exclusion list with the actual draft layer indices."""
    spec, spec_index, dotted = _spec_config(argv)
    method = spec.get('method')
    if not spec.get('model') or method not in (None, 'draft_model', 'eagle3', 'dspark'):
        return argv
    if spec.get('kv_cache_dtype') not in (None, 'auto'):
        return argv
    config_path = Path(spec['model']) / 'config.json'
    if method in (None, 'draft_model') and not config_path.is_file():
        return argv
    draft = json.loads(config_path.read_text())
    if method in (None, 'draft_model'):
        # The fork infers EAGLE3 from the model name and DSpark from its name or Qwen3 architecture.
        name = str(spec['model']).lower()
        architectures = draft.get('architectures') or []
        transformer = draft.get('transformer_layer_config') or draft
        dspark = ('dspark' in name or 'Qwen3DSparkModel' in architectures or
                  ('DSparkDraftModel' in architectures and transformer.get('model_type') == 'qwen3'))
        if 'eagle-' in name or ('eagle3' not in name and ('dflash' in name or not dspark)):
            return argv
    # Older overrides set "auto" explicitly. That still clones the unresolved CacheConfig in this fork.
    if spec.pop('kv_cache_dtype', None) == 'auto':
        argv = list(argv)
        prefix = argv[spec_index].partition('=')[0] + '=' if argv[spec_index].startswith('--') else ''
        argv[spec_index] = prefix + ('null' if dotted else json.dumps(spec, separators=(',', ':')))

    target = json.loads((Path(checkpoint) / 'config.json').read_text())
    first = (target.get('text_config') or target)['num_hidden_layers']
    count = (draft.get('transformer_layer_config') or draft)['num_hidden_layers']
    if first < 1 or count < 1:
        raise ValueError('Target and draft configs must have positive layer counts')

    # argparse uses the last occurrence. Keep exactly the exclusions the plain target would use.
    option = '--kv-cache-dtype-skip-layers'
    clean, exclusions = [], []
    i = 0
    while i < len(argv):
        arg = argv[i]
        i += 1
        flag, equals, value = arg.partition('=')
        if flag.replace('_', '-') != option:
            clean.append(arg)
            continue
        if equals:
            exclusions = [value]
        else:
            start = i
            while i < len(argv) and not argv[i].startswith('-'):
                i += 1
            exclusions = argv[start:i]
            if not exclusions:
                raise ValueError(f'{option} requires at least one layer')
    layers = list(dict.fromkeys([*exclusions, *(str(i) for i in range(first, first + count))]))
    return [*clean, option, *layers]


if __name__ == '__main__':
    for arg in draft_server_args(sys.argv[2:], sys.argv[1]):
        sys.stdout.buffer.write(arg.encode() + b'\0')
