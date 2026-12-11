"""Original LT whole-window classifier, unchanged from v5."""
import numpy as np

def classify(output, references, finite=None, threshold=.2):
    """NRMSE=sqrt(mean_(time,coordinate)((y-reference_phase)/std)^2).

    One shared integer phase for the WHOLE retained window per memory.
    Label requires unique full-window winner and full AND final-period score < threshold.
    The final period uses the phase selected by the whole window, with no refitting.
    """
    y = np.asarray(output, dtype=np.float64)
    refs = np.asarray(references, dtype=np.float64)
    b, length, dim = y.shape
    memories, period, rd = refs.shape
    if dim != rd or length < period or length % period:
        raise ValueError('Retained length must be a positive whole number of reference periods')
    scale = refs.std(axis=1, ddof=0)
    if not np.isfinite(refs).all() or np.any(scale <= 1e-12):
        raise ValueError('Reference coordinates must be finite and have nonzero variance')
    valid = np.isfinite(y).all(axis=(1, 2))
    if finite is not None:
        valid &= np.asarray(finite, dtype=bool)
    scores = np.full((b, memories), np.inf)
    tail = np.full_like(scores, np.inf)
    phases = np.full((b, memories), -1, dtype=np.int16)
    yv = y[valid]
    if len(yv):
        period_mean = yv.reshape(len(yv), -1, period, dim).mean(axis=1)
        y2 = np.mean(yv*yv, axis=1)
        ix = (np.arange(period)[:, None]+np.arange(period)[None, :]) % period
        for memory, ref in enumerate(refs):
            candidates = ref[ix]
            cross = np.einsum('btd,qtd->bqd', period_mean, candidates, optimize=True)/period
            mse = np.maximum(y2[:, None, :] + (ref*ref).mean(axis=0) - 2*cross, 0)
            errors = np.sqrt(np.mean(mse / scale[memory]**2, axis=2))
            q = np.argmin(errors, axis=1)
            scores[valid, memory] = errors[np.arange(len(yv)), q]
            phases[valid, memory] = q
            tail[valid, memory] = np.sqrt(np.mean(((yv[:, -period:]-candidates[q])/scale[memory])**2, axis=(1, 2)))
    order = np.argsort(scores, axis=1, kind='stable')
    row = np.arange(b)
    winner = order[:, 0]
    minimum, second = scores[row, winner], scores[row, order[:, 1]]
    with np.errstate(invalid='ignore'):
        unique = second - minimum > 1e-12
    # 0 matched, 1 full error, 2 tail error, 3 tie, 4 nonfinite; -1 pending elsewhere.
    reason = np.zeros(b, dtype=np.int8)
    reason[~(tail[row, winner] < threshold)] = 2
    reason[~(minimum < threshold)] = 1
    reason[~unique & valid] = 3
    reason[~valid] = 4
    labels = np.where(reason == 0, winner+1, -1).astype(np.int16)
    labels[~valid] = -2
    return dict(scores=scores, phases=phases, tail_scores=tail, labels=labels, reason=reason,
                best_memory=np.where(valid, winner+1, -1).astype(np.int16))
