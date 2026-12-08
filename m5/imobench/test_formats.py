"""formats.sensitivity: the two parser patterns (stop finals only), the candidates, and the cut-attempt final turn."""
from m5.imobench import formats


def rec(msg, fr, cut=False, model='marin'):
    if not cut:
        return {'model': model, 'cut': False, 'phase1': {'message': msg, 'finish_reason': fr}}
    return {'model': model, 'cut': True, 'phase1': {'message': {'content': '', 'reasoning_content': 'x'}, 'finish_reason': 'length'},
            'chosen': 1, 'finishing': [{'turns': [{'message': {'content': 'no'}, 'finish_reason': 'length'}]},
                                       {'turns': [{'message': {'content': 'ignored'}, 'finish_reason': 'length'},
                                                  {'message': msg, 'finish_reason': fr}]}]}


def test_patterns():
    E = formats.END
    assert formats.sensitivity(rec({'content': '', 'reasoning_content': 'work \\boxed{3}'}, 'stop')) == \
        ('sens_unclosed', 'work \\boxed{3}', False)
    assert formats.sensitivity(rec({'content': 'work' + E + ' \\boxed{3}', 'reasoning_content': ''}, 'stop')) == \
        ('sens_unopened', ' \\boxed{3}', False)
    # the model's OWN marker only: </think> for the other templates, ignored for Marin (and Marin's ignored for them)
    assert formats.sensitivity(rec({'content': 'work</think> \\boxed{3}', 'reasoning_content': ''}, 'stop',
                                   model='mochi')) == ('sens_unopened', ' \\boxed{3}', False)
    assert formats.sensitivity(rec({'content': 'work</think> \\boxed{3}', 'reasoning_content': ''}, 'stop')) is None
    assert formats.sensitivity(rec({'content': 'work' + E + ' \\boxed{3}', 'reasoning_content': ''}, 'stop',
                                   model='mochi')) is None
    assert formats.sensitivity(rec({'content': 'a</think>b' + E + 'c', 'reasoning_content': ''}, 'stop')) == \
        ('sens_unopened', 'c', False)
    # a trailing stray tag (nothing after it) stays as in the headline
    assert formats.sensitivity(rec({'content': 'work \\boxed{3}' + E, 'reasoning_content': ''}, 'stop')) is None
    assert formats.sensitivity(rec({'content': 'work \\boxed{3}' + E + '  \n', 'reasoning_content': ''}, 'stop')) is None
    assert formats.sensitivity(rec({'content': 'work \\boxed{3}</think>', 'reasoning_content': ''}, 'stop',
                                   model='mochi')) is None
    # never: length-truncated, normal answers, two END markers, both empty
    assert formats.sensitivity(rec({'content': '', 'reasoning_content': 'work'}, 'length')) is None
    assert formats.sensitivity(rec({'content': '\\boxed{3}', 'reasoning_content': 'work'}, 'stop')) is None
    assert formats.sensitivity(rec({'content': 'a' + E + 'b' + E + 'c', 'reasoning_content': ''}, 'stop')) is None
    assert formats.sensitivity(rec({'content': '', 'reasoning_content': ''}, 'stop')) is None
    # a long reasoning keeps its tail
    long = 'a' * (formats.TAIL + 10) + 'END'
    kind, cand, truncated = formats.sensitivity(rec({'content': '', 'reasoning_content': long}, 'stop'))
    assert cand.endswith('END') and len(cand) == formats.TAIL and truncated


def test_cut_attempt_uses_chosen_last_turn():
    r = rec({'content': '', 'reasoning_content': 'late \\boxed{4}'}, 'stop', cut=True)
    assert formats.sensitivity(r) == ('sens_unclosed', 'late \\boxed{4}', False)
    r['finishing'][1]['turns'][-1]['finish_reason'] = 'length'
    assert formats.sensitivity(r) is None


def test_rule_2b_marker_with_reasoning():
    E = formats.END
    kinds = lambda r: [(k, c) for k, c, _ in formats.sensitivities(r)]
    # Mochi drafting + </think> before the clean answer, reasoning field also filled: 2b only
    r = rec({'content': 'draft</think>\nclean \\boxed{3}', 'reasoning_content': 'thinking'}, 'stop', model='mochi')
    assert kinds(r) == [('sens_marker', '\nclean \\boxed{3}')]
    # empty reasoning: both (2) and (2b), same candidate
    r = rec({'content': 'draft' + E + 'clean', 'reasoning_content': ''}, 'stop')
    assert kinds(r) == [('sens_unopened', 'clean'), ('sens_marker', 'clean')]
    # never: length finals, the other model's marker, two markers, nothing after the marker
    assert kinds(rec({'content': 'draft</think>clean', 'reasoning_content': 'x'}, 'length', model='mochi')) == []
    assert kinds(rec({'content': 'draft</think>clean', 'reasoning_content': 'x'}, 'stop')) == []
    assert kinds(rec({'content': 'a</think>b</think>c', 'reasoning_content': 'x'}, 'stop', model='mochi')) == []
    assert kinds(rec({'content': 'clean</think> ', 'reasoning_content': 'x'}, 'stop', model='mochi')) == []
    # unclosed (1) has empty content, so never 2b
    assert kinds(rec({'content': '', 'reasoning_content': 'all'}, 'stop')) == [('sens_unclosed', 'all')]


def test_close_marker_any():
    assert formats.close_marker_any(rec({'content': 'a</think>b</think>', 'reasoning_content': ''}, 'length'))
    assert formats.close_marker_any(rec({'content': 'a' + formats.END, 'reasoning_content': ''}, 'stop', model='mochi'))
    assert not formats.close_marker_any(rec({'content': '\\boxed{1}', 'reasoning_content': 'x'}, 'stop'))


def test_marker_keyed_on_served_name():
    """A Marin engine (served name marin-mochi) run under the shared 'mochi' profile keeps Marin's own marker."""
    E = formats.END
    kinds = lambda r: [(k, c) for k, c, _ in formats.sensitivities(r)]
    r = rec({'content': 'x' + E + 'y', 'reasoning_content': 'r'}, 'stop', model='mochi')
    r['served_name'] = 'marin-mochi'
    assert formats.close_marker(r) == E and kinds(r) == [('sens_marker', 'y')]
    r = rec({'content': 'x</think>y', 'reasoning_content': 'r'}, 'stop', model='mochi')
    r['served_name'] = 'marin-mochi'
    assert kinds(r) == []
    assert formats.close_marker(rec({}, 'stop', model='marin')) == E          # Marin's own profile, no served name
    r = rec({'content': 'x</think>y', 'reasoning_content': 'r'}, 'stop', model='mochi')
    r['served_name'] = 'sft-mochi'
    assert formats.close_marker(r) == '</think>' and kinds(r) == [('sens_marker', 'y')]
