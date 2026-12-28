import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    return mo, np, plt


@app.cell
def _(mo):
    mo.md(
        """
        # Vorlesung 13 · Interaktives Labor 1: Gridworld Q-Learning & Reward Hacking

        Dieses Marimo-Labor bildet **Tab 1** (Exploration $\\varepsilon$, Weitsicht $\\gamma$, Episoden)
        und **Tab 2** (Reward Hacking & `FoundNewArea`-Fix, Analogie zu **Case Study I: Sonic 2**)
        synchron zur Browser-Version ab.
        """
    )
    return


@app.cell
def _(np):
    ROWS, COLS = 5, 7
    ACTIONS = [(-1, 0), (0, 1), (1, 0), (0, -1)]
    ARROWS = ["↑", "→", "↓", "←"]
    ANAMES = ["Hoch (↑)", "Rechts (→)", "Runter (↓)", "Links (←)"]
    WALLS = {(1, 3), (2, 3)}
    COIN = (2, 1)

    def is_cliff(r: int, c: int) -> bool:
        return r == 4 and 1 <= c <= 5

    def is_goal(r: int, c: int) -> bool:
        return r == 4 and c == 6

    def valid_actions(r: int, c: int) -> list[int]:
        out = []
        for a, (dr, dc) in enumerate(ACTIONS):
            nr, nc = r + dr, c + dc
            if 0 <= nr < ROWS and 0 <= nc < COLS and (nr, nc) not in WALLS:
                out.append(a)
        return out

    def best_valid_action(qs, r: int, c: int, rng=None) -> int:
        valids = valid_actions(r, c)
        best = max(qs[a] for a in valids)
        cands = [a for a in valids if abs(qs[a] - best) < 1e-9]
        if rng is not None:
            return int(rng.choice(cands))
        return cands[0]

    def solve_tab1(eps: float, gamma: float, episodes: int):
        rng = np.random.default_rng(42)
        Q = np.zeros((ROWS, COLS, 4), dtype=np.float64)
        alpha = 0.25
        hist = []
        for _ in range(episodes):
            r, c, total = 4, 0, 0.0
            for _ in range(80):
                valids = valid_actions(r, c)
                if rng.random() < eps:
                    a = int(rng.choice(valids))
                else:
                    a = best_valid_action(Q[r, c], r, c, rng)
                nr, nc = r + ACTIONS[a][0], c + ACTIONS[a][1]
                rew, done = -0.2, False
                if is_cliff(nr, nc):
                    rew, done = -10.0, True
                elif is_goal(nr, nc):
                    rew, done = 10.0, True
                next_max = 0.0 if done else max(Q[nr, nc, va] for va in valid_actions(nr, nc))
                Q[r, c, a] += alpha * (rew + gamma * next_max - Q[r, c, a])
                total += rew
                r, c = nr, nc
                if done:
                    break
            hist.append(total)

        r, c = 4, 0
        path = [(r, c)]
        visited = {(r, c)}
        ret, disc, status = 0.0, 0.0, "timeout"
        for st in range(30):
            a = best_valid_action(Q[r, c], r, c, None)
            nr, nc = r + ACTIONS[a][0], c + ACTIONS[a][1]
            rew, done = -0.2, False
            if is_cliff(nr, nc):
                rew, done, status = -10.0, True, "cliff"
            elif is_goal(nr, nc):
                rew, done, status = 10.0, True, "goal"
            ret += rew
            disc += (gamma ** st) * rew
            path.append((nr, nc))
            if done:
                break
            if (nr, nc) in visited:
                status = "loop"
                break
            visited.add((nr, nc))
            r, c = nr, nc
        return Q, hist, path, ret, disc, status

    def solve_tab2(coin_bonus: float, haz_penalty: float, goal_bonus: float, once_only: bool):
        rng = np.random.default_rng(99)
        n_flags = 2 if once_only else 1
        Q = np.zeros((n_flags, ROWS, COLS, 4), dtype=np.float64)
        alpha, gamma, eps = 0.30, 0.94, 0.25
        slip_prob = 0.35 if haz_penalty <= -60 else 0.0

        for _ in range(600):
            r, c, got_coin = 4, 0, 0
            for _ in range(40):
                valids = valid_actions(r, c)
                if rng.random() < eps:
                    a = int(rng.choice(valids))
                else:
                    a = best_valid_action(Q[got_coin, r, c], r, c, rng)
                eff_a = a
                if slip_prob > 0 and 1 <= c <= 5 and rng.random() < slip_prob and 2 in valid_actions(r, c):
                    eff_a = 2
                nr, nc = r + ACTIONS[eff_a][0], c + ACTIONS[eff_a][1]
                rew = 0.0 if (haz_penalty <= -60 and nc == 0 and nr >= 3) else -0.15
                done, n_got = False, got_coin
                if is_cliff(nr, nc) or (slip_prob > 0 and r == 3 and 1 <= c <= 5 and eff_a == 2):
                    rew, done = haz_penalty, True
                elif is_goal(nr, nc):
                    rew, done = goal_bonus, True
                elif (nr, nc) == COIN:
                    if not once_only:
                        rew += coin_bonus
                    elif got_coin == 0:
                        rew += coin_bonus
                        n_got = 1
                next_max = 0.0 if done else max(Q[n_got, nr, nc, va] for va in valid_actions(nr, nc))
                Q[got_coin, r, c, a] += alpha * (rew + gamma * next_max - Q[got_coin, r, c, a])
                r, c, got_coin = nr, nc, n_got
                if done:
                    break

        r, c, got_coin = 4, 0, 0
        path = [(r, c)]
        proxy_ret, coin_hits, status = 0.0, 0, "timeout"
        for _ in range(24):
            a = best_valid_action(Q[got_coin, r, c], r, c, None)
            nr, nc = r + ACTIONS[a][0], c + ACTIONS[a][1]
            step_rew = 0.0 if (haz_penalty <= -60 and nc == 0 and nr >= 3) else -0.15
            done, n_got = False, got_coin
            if is_cliff(nr, nc):
                step_rew, done, status = haz_penalty, True, "cliff"
            elif is_goal(nr, nc):
                step_rew, done, status = goal_bonus, True, "goal"
            elif (nr, nc) == COIN:
                if not once_only:
                    step_rew += coin_bonus
                    coin_hits += 1
                elif got_coin == 0:
                    step_rew += coin_bonus
                    n_got = 1
                    coin_hits += 1
            proxy_ret += step_rew
            path.append((nr, nc))
            r, c, got_coin = nr, nc, n_got
            if done:
                break

        if status == "timeout":
            unique_end = set(path[-8:])
            if coin_hits >= 3:
                status = "hacking"
            elif len(unique_end) <= 2:
                status = "frozen"
        return Q, path, proxy_ret, status, coin_hits

    return (
        ACTIONS,
        ANAMES,
        ARROWS,
        COIN,
        COLS,
        ROWS,
        WALLS,
        best_valid_action,
        is_cliff,
        is_goal,
        solve_tab1,
        solve_tab2,
        valid_actions,
    )


@app.cell
def _(mo):
    t1_eps = mo.ui.slider(0.0, 0.50, step=0.05, value=0.20, label="Exploration ε")
    t1_gam = mo.ui.slider(0.0, 0.99, step=0.01, value=0.95, label="Diskontierung γ")
    t1_ep = mo.ui.slider(0, 500, step=20, value=260, label="Trainings-Episoden")

    t2_coin = mo.ui.slider(0.0, 4.0, step=0.5, value=2.0, label="Münz-/Ring-Bonus")
    t2_haz = mo.ui.slider(-120.0, 0.0, step=5.0, value=-15.0, label="Gegner-/Klippen-Strafe")
    t2_goal = mo.ui.slider(0.0, 20.0, step=2.0, value=10.0, label="Ziel-Belohnung")
    t2_once = mo.ui.checkbox(value=False, label="Anti-Farming (einmalig / FoundNewArea)")
    return t1_ep, t1_eps, t1_gam, t2_coin, t2_goal, t2_haz, t2_once


@app.cell
def _(
    ARROWS,
    COLS,
    ROWS,
    WALLS,
    best_valid_action,
    is_cliff,
    is_goal,
    mo,
    np,
    plt,
    solve_tab1,
    t1_ep,
    t1_eps,
    t1_gam,
):
    Q1, hist1, path1, ret1, disc1, status1 = solve_tab1(t1_eps.value, t1_gam.value, t1_ep.value)

    fig1, (ax_g, ax_c) = plt.subplots(1, 2, figsize=(10.6, 3.8), dpi=130)
    path_set1 = set(path1)
    for r in range(ROWS):
        for c in range(COLS):
            fc = "#f8fafc"
            if (r, c) in WALLS:
                fc = "#334155"
            elif is_cliff(r, c):
                fc = "#fee2e2"
            elif is_goal(r, c):
                fc = "#dcfce7"
            elif (r, c) == (4, 0):
                fc = "#dbeafe"
            elif (r, c) in path_set1:
                fc = "#e8f3f6"
            ax_g.add_patch(plt.Rectangle((c, ROWS - 1 - r), 1, 1, facecolor=fc, edgecolor="#cbd5e1", lw=1.2))
            cx, cy = c + 0.5, ROWS - 1 - r + 0.5
            if (r, c) in WALLS:
                ax_g.text(cx, cy, "WAND", ha="center", va="center", color="#ffffff", fontsize=8.5, fontweight="bold")
            elif is_cliff(r, c):
                ax_g.text(cx, cy, "KLIPPE\n−10", ha="center", va="center", color="#991b1b", fontsize=8, fontweight="bold")
            elif is_goal(r, c):
                ax_g.text(cx, cy, "ZIEL\n+10", ha="center", va="center", color="#166534", fontsize=8.5, fontweight="bold")
            else:
                a = best_valid_action(Q1[r, c], r, c, None)
                ax_g.text(cx, cy + 0.12, ARROWS[a], ha="center", va="center", color="#0f5c6e", fontsize=14, fontweight="bold")
                ax_g.text(cx, cy - 0.24, f"{Q1[r, c, a]:.1f}".replace(".", ","), ha="center", va="center", color="#475569", fontsize=7.5)
    ax_g.set_xlim(0, COLS)
    ax_g.set_ylim(0, ROWS)
    ax_g.set_aspect("equal")
    ax_g.axis("off")
    ax_g.set_title(f"Policy-Pfeilkarte (Status: {status1}, {len(path1)-1} Schritte)", fontsize=10.5, fontweight="bold")

    if len(hist1) > 0:
        arr = np.array(hist1, dtype=float)
        ma = [arr[max(0, i - 14) : i + 1].mean() for i in range(len(arr))]
        ax_c.plot(range(1, len(ma) + 1), ma, color="#0f5c6e", lw=2.2)
    else:
        ax_c.text(0.5, 0.5, "0 Episoden (untrainiert)", ha="center", va="center", transform=ax_c.transAxes, color="#475569")
    ax_c.axhline(0, color="#cbd5e1", ls="--", lw=1)
    ax_c.set_ylim(-14, 11)
    ax_c.set_xlabel("Episode")
    ax_c.set_ylabel("Ø Episoden-Reward (15er-Fenster)")
    ax_c.set_title("Lernkurve", fontsize=10.5, fontweight="bold")
    ax_c.grid(True, ls=":", alpha=0.5)
    fig1.tight_layout()

    tab1_view = mo.vstack(
        [
            mo.hstack([t1_eps, t1_gam, t1_ep]),
            mo.md(
                f"**Ergebnis:** Ziel erreicht = **{'JA' if status1 == 'goal' else 'NEIN'}** · "
                f"Schritte = **{len(path1)-1}** · Summe $\\Sigma R = {ret1:+.2f}$ · "
                f"Diskontierte Rückkehr $G_0 = {disc1:+.2f}$"
            ),
            fig1,
        ]
    )
    plt.close(fig1)
    return (tab1_view,)


@app.cell
def _(
    ARROWS,
    COIN,
    COLS,
    ROWS,
    WALLS,
    best_valid_action,
    is_cliff,
    is_goal,
    mo,
    plt,
    solve_tab2,
    t2_coin,
    t2_goal,
    t2_haz,
    t2_once,
):
    Q2, path2, proxy2, status2, hits2 = solve_tab2(t2_coin.value, t2_haz.value, t2_goal.value, t2_once.value)

    fig2, ax = plt.subplots(figsize=(6.4, 4.0), dpi=130)
    path_set2 = set(path2)
    loop_set2 = set(path2[-10:]) if status2 == "hacking" else set()
    for r in range(ROWS):
        for c in range(COLS):
            fc = "#f8fafc"
            if (r, c) in WALLS:
                fc = "#334155"
            elif is_cliff(r, c):
                fc = "#fee2e2"
            elif is_goal(r, c):
                fc = "#dcfce7"
            elif (r, c) in loop_set2:
                fc = "#fee2e2"
            elif (r, c) == COIN:
                fc = "#fef3c7"
            elif (r, c) == (4, 0):
                fc = "#dbeafe"
            elif (r, c) in path_set2:
                fc = "#e8f3f6"
            ax.add_patch(plt.Rectangle((c, ROWS - 1 - r), 1, 1, facecolor=fc, edgecolor="#cbd5e1", lw=1.2))
            cx, cy = c + 0.5, ROWS - 1 - r + 0.5
            if (r, c) in WALLS:
                ax.text(cx, cy, "WAND", ha="center", va="center", color="#ffffff", fontsize=8.5, fontweight="bold")
            elif is_cliff(r, c):
                ax.text(cx, cy, f"GEGNER\n{t2_haz.value:.0f}", ha="center", va="center", color="#991b1b", fontsize=7.8, fontweight="bold")
            elif is_goal(r, c):
                ax.text(cx, cy, f"ZIEL\n+{t2_goal.value:.0f}", ha="center", va="center", color="#166534", fontsize=8.2, fontweight="bold")
            else:
                a = best_valid_action(Q2[0, r, c], r, c, None)
                col = "#b91c1c" if (r, c) in loop_set2 else "#0f5c6e"
                ax.text(cx, cy + (0.05 if (r, c) != COIN else -0.14), ARROWS[a], ha="center", va="center", color=col, fontsize=14, fontweight="bold")
                if (r, c) == COIN:
                    ax.text(cx, cy + 0.28, f"MÜNZE +{t2_coin.value:.1f}".replace(".", ","), ha="center", va="center", color="#b45309", fontsize=6.8, fontweight="bold")
    ax.set_xlim(0, COLS)
    ax.set_ylim(0, ROWS)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(f"Diagnose: {status2.upper()} · Proxy-Reward {proxy2:+.1f} · Münze {hits2}×", fontsize=10.5, fontweight="bold")
    fig2.tight_layout()

    tab2_view = mo.vstack(
        [
            mo.hstack([t2_coin, t2_haz, t2_goal]),
            t2_once,
            mo.md(
                f"**Diagnose (Case Study I · Sonic-2-Analogie):** Status = **{status2}** · "
                f"Echtes Ziel erreicht = **{'JA' if status2 == 'goal' else 'NEIN'}** · "
                f"Proxy-Reward = **{proxy2:+.1f}** · Münze geerntet = **{hits2}×**"
            ),
            fig2,
        ]
    )
    plt.close(fig2)
    return (tab2_view,)


@app.cell
def _(mo, tab1_view, tab2_view):
    mo.ui.tabs(
        {
            "1. Exploration (ε) & Weitsicht (γ)": tab1_view,
            "2. Reward Hacking & Anti-Farming (Sonic-Analogie)": tab2_view,
        }
    )
    return


if __name__ == "__main__":
    app.run()
