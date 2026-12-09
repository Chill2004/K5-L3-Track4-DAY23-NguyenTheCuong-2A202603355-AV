"""Day 23 · AV · các hàm bạn viết (TODO 1-7, bonus ORU).

``tracker.py`` (given) gọi các hàm này trong vòng lặp tracking-by-detection: predict → cost
Mahalanobis có gate → gán → update → vòng đời. Chạy test từng TODO: ``python -m pytest -q tests -k todo1``.

Quy ước
* Trạng thái mỗi track (hệ world, m và m/s): ``x = [px, py, vx, vy]``.
* Phép đo LiDAR (đã đổi sang hệ world): ``z = [px, py]``, nên ``H = [[1,0,0,0],[0,1,0,0]]``.
* Cost càng nhỏ càng giống; ``INF_COST`` = bị gate loại.
"""
from __future__ import annotations

import numpy as np

INF_COST = 1e6
H_POS = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])

__all__ = ["kf_predict", "kf_update", "mahalanobis_cost", "associate", "lifecycle_step", "two_stage_associate",
           "nis_check", "CHI2_95", "oru_reupdate", "INF_COST", "H_POS"]


# ----------------------------------------------------------------------------- TODO 1
def kf_predict(x, P, dt, sigma_a):
    """Bước predict với mô hình vận tốc không đổi (CV), số chiều bất kỳ.

    Trạng thái ``x = [p (n), v (n)]``. ``p' = p + v dt``, ``v' = v`` cộng một gia tốc trắng
    chưa biết, độ lệch chuẩn ``sigma_a`` mỗi trục (discrete white-noise acceleration):

    * ``F = [[I, dt I], [0, I]]``
    * ``G = [[dt^2/2 I], [dt I]]`` (2n x n), ``Q = G diag(sigma_a^2) G^T``
    * ``x' = F x``, ``P' = F P F^T + Q``

    Args:
        x: (2n,). P: (2n, 2n). dt: s. sigma_a: số hoặc (n,) (m/s^2).

    Returns:
        ``(x_pred, P_pred)`` (mảng mới, không sửa đầu vào).
    """
    # >>> TODO 1
    x = np.asarray(x, dtype=float)
    P = np.asarray(P, dtype=float)
    n = x.shape[0] // 2                      # số chiều vị trí (AV: 2)
    I = np.eye(n)
    Z = np.zeros((n, n))
    F = np.block([[I, dt * I], [Z, I]])      # p' = p + v dt, v' = v
    G = np.vstack([0.5 * dt ** 2 * I, dt * I])   # gia tốc trắng tác động lên p và v
    sa = np.broadcast_to(np.asarray(sigma_a, dtype=float), (n,))
    Q = G @ np.diag(sa ** 2) @ G.T           # nhiễu quá trình
    x_pred = F @ x
    P_pred = F @ P @ F.T + Q
    return x_pred, P_pred
    # <<< TODO 1


# ----------------------------------------------------------------------------- TODO 2
def kf_update(x, P, z, R, H=H_POS):
    """Bước update: trộn dự đoán và phép đo theo độ bất định.

    * ``y = z - H x``, ``S = H P H^T + R``, ``K = P H^T S^-1``, ``x' = x + K y``
    * Joseph: ``P' = (I - K H) P (I - K H)^T + K R K^T``
    * ``NIS = y^T S^-1 y`` (bộ lọc trung thực: trung bình ≈ số chiều của z = 2)

    Returns:
        ``(x_new, P_new, nis)``.
    """
    # >>> TODO 2
    x = np.asarray(x, dtype=float)
    P = np.asarray(P, dtype=float)
    z = np.asarray(z, dtype=float)
    R = np.asarray(R, dtype=float)
    H = np.asarray(H, dtype=float)
    y = z - H @ x                            # innovation: đo trừ dự đoán
    S = H @ P @ H.T + R                      # hiệp phương sai của innovation
    S_inv = np.linalg.inv(S)
    K = P @ H.T @ S_inv                      # Kalman gain
    x_new = x + K @ y
    IKH = np.eye(P.shape[0]) - K @ H
    P_new = IKH @ P @ IKH.T + K @ R @ K.T    # dạng Joseph: luôn đối xứng, xác định dương
    nis = float(y @ S_inv @ y)               # NIS = y^T S^-1 y
    return x_new, P_new, nis
    # <<< TODO 2


# ----------------------------------------------------------------------------- TODO 3
def mahalanobis_cost(xs, Ps, zs, Rs, gate=9.21, H=H_POS):
    """Ma trận khoảng cách Mahalanobis bình phương ``d2[i, j] = y^T S^-1 y`` có gate χ².

    Với track ``i`` (dự đoán ``xs[i]``, ``Ps[i]``) và detection ``j`` (``zs[j]``, ``Rs[j]``):
    ``y = z_j - H x_i``, ``S = H P_i H^T + R_j``. Cặp có ``d2 > gate`` nhận ``INF_COST``.
    ``gate = 9.21`` là phân vị 99 % của χ² 2 bậc tự do: một detection đúng của track này rơi
    ngoài gate chỉ 1 % số lần, nếu bộ lọc trung thực.

    Args:
        xs: (T, 4). Ps: (T, 4, 4). zs: (D, 2). Rs: (D, 2, 2).

    Returns:
        (T, D) cost.
    """
    # >>> TODO 3
    H = np.asarray(H, dtype=float)
    xs = np.asarray(xs, dtype=float).reshape(-1, H.shape[1])
    Ps = np.asarray(Ps, dtype=float).reshape(-1, H.shape[1], H.shape[1])
    zs = np.asarray(zs, dtype=float).reshape(-1, H.shape[0])
    Rs = np.asarray(Rs, dtype=float).reshape(-1, H.shape[0], H.shape[0])
    T, D = xs.shape[0], zs.shape[0]
    cost = np.full((T, D), INF_COST, dtype=float)
    for i in range(T):
        z_pred = H @ xs[i]                   # vị trí dự đoán của track i
        HPH = H @ Ps[i] @ H.T                # độ bất định vị trí của track i
        for j in range(D):
            y = zs[j] - z_pred
            S = HPH + Rs[j]
            d2 = float(y @ np.linalg.solve(S, y))   # y^T S^-1 y
            if d2 <= gate:                   # ngoài gate χ² → giữ INF_COST
                cost[i, j] = d2
    return cost
    # <<< TODO 3


# ----------------------------------------------------------------------------- TODO 4
def associate(cost, method="hungarian", max_cost=INF_COST / 2):
    """Gán track ↔ detection một-một từ ma trận cost.

    * ``"hungarian"``: trong các cặp qua gate, ghép **được nhiều cặp nhất**, rồi tổng cost nhỏ nhất. Cách làm:
      thay mọi ô ``> max_cost`` bằng ``INF_COST`` *trước* khi gọi ``linear_sum_assignment`` (đã cho),
      rồi bỏ các cặp vẫn ``> max_cost``. (Lọc *sau* khi giải sẽ mất cặp hợp lệ: thử ``[[.49, .51], [0, .49]]``
      với ``max_cost = .5``.)
    * ``"greedy"``: lặp lấy cặp còn lại có cost nhỏ nhất, ghép, bỏ hàng và cột của nó.
    * Cặp có ``cost > max_cost`` không bao giờ được ghép.

    Returns:
        ``(matches, unmatched_rows, unmatched_cols)``; ``matches`` là list ``(row, col)`` tăng
        dần theo ``row``; hai list còn lại tăng dần.
    """
    from day23_common.assign import linear_sum_assignment
    # >>> TODO 4
    C = np.asarray(cost, dtype=float)
    if C.ndim != 2:
        C = C.reshape(0, 0)
    n_rows, n_cols = C.shape
    matches = []
    if n_rows > 0 and n_cols > 0:
        if method == "hungarian":
            C_gated = np.where(C > max_cost, INF_COST, C)   # gate TRƯỚC khi giải
            rows, cols = linear_sum_assignment(C_gated)
            matches = [(int(r), int(c)) for r, c in zip(rows, cols) if C[r, c] <= max_cost]
        elif method == "greedy":
            # duyệt mọi ô theo cost tăng dần, lấy ô nhỏ nhất mà hàng và cột còn trống
            order = np.argsort(C, axis=None, kind="stable")
            used_r, used_c = set(), set()
            for flat in order:
                r, c = divmod(int(flat), n_cols)
                if C[r, c] > max_cost:
                    break                    # các ô sau còn lớn hơn: dừng
                if r in used_r or c in used_c:
                    continue
                matches.append((r, c))
                used_r.add(r)
                used_c.add(c)
        else:
            raise ValueError(f"method không hợp lệ: {method}")
    matches.sort()
    matched_r = {r for r, _ in matches}
    matched_c = {c for _, c in matches}
    unmatched_rows = [r for r in range(n_rows) if r not in matched_r]
    unmatched_cols = [c for c in range(n_cols) if c not in matched_c]
    return matches, unmatched_rows, unmatched_cols
    # <<< TODO 4


# ----------------------------------------------------------------------------- TODO 5
def lifecycle_step(track, matched, n_init=3, max_age=10):
    """Cập nhật vòng đời một track sau một khung (sửa tại chỗ, trả lại ``track``).

    ``state`` ∈ {"tentative", "confirmed", "deleted"}; ``hits``; ``time_since_update``.

    * Được ghép: ``hits += 1``, ``time_since_update = 0``; "tentative" đủ ``n_init`` lần → "confirmed".
    * Không được ghép: ``time_since_update += 1``; "tentative" bị xoá ngay;
      "confirmed" bị xoá khi ``time_since_update > max_age``.
    """
    # >>> TODO 5
    if track["state"] == "deleted":
        return track
    if matched:
        track["hits"] += 1
        track["time_since_update"] = 0
        if track["state"] == "tentative" and track["hits"] >= n_init:
            track["state"] = "confirmed"         # đủ n_init lần ghép → tin là vật thật
    else:
        track["time_since_update"] += 1
        if track["state"] == "tentative":
            track["state"] = "deleted"           # track mới mà hụt một khung: coi là nhiễu
        elif track["time_since_update"] > max_age:
            track["state"] = "deleted"           # mất dấu quá lâu
    return track
    # <<< TODO 5


# ----------------------------------------------------------------------------- TODO 6
def two_stage_associate(cost_fn, track_idx, det_scores, high=0.5, low=0.1, method="hungarian",
                        gate_1=9.21, gate_2=5.99):
    """Ghép hai tầng kiểu ByteTrack.

    1. Mọi track trong ``track_idx`` với detection ``score >= high`` (gate ``gate_1``).
    2. Track còn lại với detection ``low <= score < high`` (gate chặt hơn ``gate_2``,
       5.99 = χ² 95 %, 2 bậc tự do).
    3. Detection điểm thấp không được ghép thì bỏ.

    Args:
        cost_fn: ``cost_fn(tracks: list[int], dets: list[int]) -> (len(tracks), len(dets))``.

    Returns:
        ``(matches, unmatched_tracks, unmatched_high_dets)`` theo chỉ số gốc.
    """
    # >>> TODO 6
    track_idx = [int(t) for t in track_idx]
    scores = np.asarray(det_scores, dtype=float).reshape(-1)
    high_dets = [int(j) for j in np.nonzero(scores >= high)[0]]
    low_dets = [int(j) for j in np.nonzero((scores >= low) & (scores < high))[0]]

    # Tầng 1: mọi track × detection điểm cao, gate_1
    matches = []
    if track_idx and high_dets:
        m1, ur1, uc1 = associate(cost_fn(track_idx, high_dets), method, gate_1)
        matches += [(track_idx[r], high_dets[c]) for r, c in m1]    # đổi chỉ số cục bộ → gốc
        rest_tracks = [track_idx[r] for r in ur1]
        unmatched_high = [high_dets[c] for c in uc1]
    else:
        rest_tracks = list(track_idx)
        unmatched_high = list(high_dets)

    # Tầng 2: track còn lại × detection điểm thấp, gate_2 chặt hơn
    if rest_tracks and low_dets:
        m2, ur2, _ = associate(cost_fn(rest_tracks, low_dets), method, gate_2)
        matches += [(rest_tracks[r], low_dets[c]) for r, c in m2]
        rest_tracks = [rest_tracks[r] for r in ur2]
    # Tầng 3: detection điểm thấp không được ghép thì bỏ (không trả về)

    matches.sort()
    return matches, rest_tracks, unmatched_high
    # <<< TODO 6


# ----------------------------------------------------------------------------- TODO 7
CHI2_95 = {1: (0.000982, 5.024), 2: (0.0506, 7.378), 3: (0.216, 9.348), 4: (0.484, 11.143)}
"""Hai đầu của khoảng 95 % (phân vị 2.5 % và 97.5 %) của χ² theo số bậc tự do (given)."""


def nis_check(nis, dof=2):
    """Bộ lọc có nhất quán không? Tóm tắt các giá trị NIS của mọi lần update.

    Nếu nhiễu thật đúng như ``Q``, ``R`` bộ lọc giả định (và mỗi phép đo được ghép đúng vật), mỗi NIS là
    một mẫu χ² với ``dof`` bậc tự do: trung bình ≈ ``dof`` và khoảng 95 % số mẫu nằm trong ``CHI2_95[dof]``.
    Trong tracker, NIS chỉ tính trên các cặp **đã qua gate và được ghép**, nên hơi lệch thấp (gate 9.21
    cắt đuôi: trung bình còn ≈ 1.9 thay vì 2) và ghép nhầm làm nó lệch cao. Vì vậy ngưỡng kết luận
    rộng ±20 %. ``dof`` nhận 1–4. ``frac_in_95`` của mảng rỗng là nan.

    Returns:
        dict ``mean``, ``frac_in_95`` (tỉ lệ mẫu trong khoảng 95 %), ``verdict``:
        ``"overconfident"`` nếu ``mean > 1.2 * dof`` (bộ lọc tự tin hơn thực tế: Q hoặc R quá nhỏ),
        ``"underconfident"`` nếu ``mean < 0.8 * dof`` (quá thận trọng: Q hoặc R quá lớn),
        còn lại ``"consistent"``. Mảng rỗng: ``mean`` = nan, ``verdict`` = ``"no data"``.
    """
    # >>> TODO 7
    v = np.asarray(nis, dtype=float).reshape(-1)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"mean": float("nan"), "frac_in_95": float("nan"), "verdict": "no data"}
    lo, hi = CHI2_95[dof]
    mean = float(v.mean())
    frac_in_95 = float(np.mean((v >= lo) & (v <= hi)))   # tỉ lệ mẫu trong khoảng 95 % của χ²(dof)
    if mean > 1.2 * dof:
        verdict = "overconfident"      # sai lệch thật lớn hơn S khai báo: Q hoặc R quá nhỏ
    elif mean < 0.8 * dof:
        verdict = "underconfident"     # sai lệch thật nhỏ hơn S: Q hoặc R quá lớn
    else:
        verdict = "consistent"
    return {"mean": mean, "frac_in_95": frac_in_95, "verdict": verdict}
    # <<< TODO 7


# ============================================================================= BONUS (không bắt buộc)
def oru_reupdate(x_last, P_last, z_last, z_new, gap, dt, sigma_a, R, H=H_POS):
    """BONUS · Observation-centric re-update (OC-SORT): sửa trạng thái sau một quãng bị che.

    Bật bằng ``Config(oru=True)``. Đo xem nó có giúp trong kịch bản này không, đừng giả định.

    Track mất phép đo ``gap`` bước (từ lúc ghép lần cuối với ``z_last`` tới bây giờ, ghép với
    ``z_new``). Trong quãng đó bộ lọc chỉ predict, nên vận tốc cũ trôi đi. ORU quay lại trạng
    thái đã lưu ngay sau lần update cuối (``x_last``, ``P_last``) và chạy lại ``gap`` bước,
    mỗi bước predict rồi update với một **phép đo ảo** nằm trên đoạn thẳng từ ``z_last`` tới
    ``z_new``: ``z_i = z_last + (z_new - z_last) * i / gap`` với ``i = 1..gap`` (bước cuối chính
    là ``z_new``). Dùng ``R`` cho mọi bước.

    Returns:
        ``(x, P)`` sau bước cuối.
    """
    # >>> BONUS
    x = np.asarray(x_last, dtype=float).copy()      # quay lại trạng thái ngay sau lần update thật cuối
    P = np.asarray(P_last, dtype=float).copy()
    z_last = np.asarray(z_last, dtype=float)
    z_new = np.asarray(z_new, dtype=float)
    gap = int(gap)
    for i in range(1, gap + 1):
        x, P = kf_predict(x, P, dt, sigma_a)
        z_virtual = z_last + (z_new - z_last) * i / gap   # phép đo ảo trên đoạn thẳng z_last → z_new
        x, P, _ = kf_update(x, P, z_virtual, R, H)
    return x, P
    # <<< BONUS
