"""Answer-format sensitivities for IMO-AnswerBench (evalcoord rulings 12-06, applied identically to every row).

The headline never changes: the candidate is the final content only (eval_grade). Two parser outcomes leave the answer
outside that content. Each gets a sensitivity grade, reported next to the headline:

- 'sens_unclosed': the model opened its reasoning block and stopped without closing it, so the server's reasoning
  parser returned everything as reasoning. Selected when the final turn ended with finish_reason 'stop', its content
  is empty and its reasoning is not. Never a length-truncated final. Candidate: the reasoning, its last TAIL characters
  (the answer is at its end; a whole 40k-token reasoning would not fit the judge's prompt).
- 'sens_unopened': the model wrote its reasoning without opening the block and then closed it, so the parser returned
  everything as content (Marin's <|end_think|> partway through). Selected when the final turn ended with 'stop', its
  reasoning is empty, its content holds exactly one of the model's OWN close marker (close_marker(): by served name,
  then eval_gen profile; <|end_think|> for Marin, </think> for every other template; the other marker is ignored) and
  the text after it is not empty (a trailing stray tag leaves the attempt as in the headline). Candidate: only the
  text after the marker. ev2-mochi's unified rule for every bench (12-06).

- 'sens_marker' (rule 2b, evalcoord 12-06, separate from the two above): the final content holds exactly one of the
  model's own close marker with non-empty text after it, whatever the reasoning field holds (e.g. drafting + </think>
  before the clean answer). Selected on 'stop' finals only. Candidate: only the text after the marker. It contains
  every 'sens_unopened' attempt (same candidate) and adds those with reasoning.
Diagnostic: `close_marker_any` = any think-close marker (</think> or <|end_think|>) anywhere in the final content.

The final turn is phase 1 when the attempt was not cut, else the chosen finishing attempt's last turn
(gen_flat.final_content's choice).
"""
END = '<|end_think|>'
CLOSE = {'marin': END}          # eval_gen profile -> the model's own end-of-reasoning marker
SERVED_CLOSE = {'marin-mochi': END}   # served name -> marker: a Marin engine run under the shared 'mochi' profile
DEFAULT_CLOSE = '</think>'
TAIL = 24000


def close_marker(rec):
    """The model's own close marker: by served name first (the engine that answered), then by eval_gen profile."""
    return SERVED_CLOSE.get(rec.get('served_name')) or CLOSE.get(rec.get('model'), DEFAULT_CLOSE)


def final_turn(rec):
    """(message, finish_reason) of the attempt's answer turn."""
    if not rec.get('cut'):
        p = rec['phase1']
        return p['message'], p.get('finish_reason')
    a = rec['finishing'][rec['chosen']]
    if not a['turns']:
        return {}, None
    t = a['turns'][-1]
    return t['message'], t.get('finish_reason')


def sensitivity(rec):
    """(kind, candidate, truncated) when the attempt's final matches one of the two patterns, else None. `truncated`:
    the unclosed candidate is only the reasoning's tail."""
    m, fr = final_turn(rec)
    if fr != 'stop':
        return None
    content, reasoning = m.get('content') or '', m.get('reasoning_content') or ''
    if not content.strip() and reasoning.strip():
        return 'sens_unclosed', reasoning[-TAIL:], len(reasoning) > TAIL
    close = close_marker(rec)
    if not reasoning.strip() and content.count(close) == 1:
        after = content.split(close, 1)[1]
        if after.strip():
            return 'sens_unopened', after, False
    return None


def sensitivities(rec):
    """Every (kind, candidate, truncated) the attempt's final qualifies for: 'sens_unclosed' or 'sens_unopened' (at most
    one; sensitivity()), and 'sens_marker' (rule 2b)."""
    out = [s] if (s := sensitivity(rec)) else []
    m, fr = final_turn(rec)
    content, close = m.get('content') or '', close_marker(rec)
    if fr == 'stop' and content.count(close) == 1:
        after = content.split(close, 1)[1]
        if after.strip():
            out.append(('sens_marker', after, False))
    return out


def close_marker_any(rec):
    content = final_turn(rec)[0].get('content') or ''
    return END in content or DEFAULT_CLOSE in content
