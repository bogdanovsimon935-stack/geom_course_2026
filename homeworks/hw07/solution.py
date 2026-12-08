from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.animation import FuncAnimation, PillowWriter


# ==========================================
# НАСТРОЙКИ ЭПОХ (меняются в одном месте)
# ==========================================
EPOCH_IDX_1 = 4    # Первая эпоха (промежуточная, не 0 и не 17)
EPOCH_IDX_2 = 14   # Вторая эпоха (более молодая)
CAMERA_EPOCH_IDX = EPOCH_IDX_1  # Эпоха для экспериментов с камерой и маской


def find_control_points(active_2d: np.ndarray, temp_2d: np.ndarray, x_m: np.ndarray, z_m: np.ndarray, k: int) -> dict:
    """Находит 3 активные ячейки: A (мин. z), B (середина диапазона z), C (макс. z)."""
    active_j, active_i = np.where(active_2d == 1)
    z_min_j = active_j.min()
    z_max_j = active_j.max()
    z_mid_target = 0.5 * (z_m[z_min_j] + z_m[z_max_j])

    # A: наименьшее z
    idx_a = np.where(active_j == z_min_j)[0][0]
    ja, ia = int(active_j[idx_a]), int(active_i[idx_a])

    # C: наибольшее z
    idx_c = np.where(active_j == z_max_j)[0][0]
    jc, ic = int(active_j[idx_c]), int(active_i[idx_c])

    # B: активная ячейка, ближайшая к середине диапазона z
    mid_idx = int(np.argmin(np.abs(z_m[active_j] - z_mid_target)))
    jb, ib = int(active_j[mid_idx]), int(active_i[mid_idx])

    points = {}
    for label, (j, i) in zip(["A", "B", "C"], [(ja, ia), (jb, ib), (jc, ic)]):
        points[label] = {
            "k": k,
            "j": j,
            "i": i,
            "x": float(x_m[i]),
            "z": float(z_m[j]),
            "T": float(temp_2d[j, i]),
        }
    return points


def main():
    # 1. Загрузка данных и настройка папки вывода figures/hw07
    base_dir = Path(__file__).resolve().parent
    data_path = base_dir / "data" / "thermal_history.npz"
    out_dir = base_dir.parents[1] / "figures" / "hw07"
    out_dir.mkdir(parents=True, exist_ok=True)

    with np.load(data_path, allow_pickle=False) as data:
        x_m = data["x_m"]
        z_m = data["z_m"]
        ages_ma = data["ages_ma"]
        temperature_c = data["temperature_C"]
        active = data["active"]

    # 2. Проверка данных и выбранных эпох
    assert x_m.shape == (46,), f"Неверная форма x_m: {x_m.shape}"
    assert z_m.shape == (112,), f"Неверная форма z_m: {z_m.shape}"
    assert ages_ma.shape == (18,), f"Неверная форма ages_ma: {ages_ma.shape}"
    assert temperature_c.shape == (18, 112, 46), f"Неверная форма temperature_C: {temperature_c.shape}"
    assert active.shape == (18, 112, 46), f"Неверная форма active: {active.shape}"

    assert np.all(np.diff(x_m) > 0), "x_m не возрастает строго"
    assert np.all(np.diff(z_m) > 0), "z_m не возрастает строго"
    assert np.all(np.diff(ages_ma) < 0), "ages_ma не убывает строго"
    assert set(np.unique(active)).issubset({0, 1}), "Маска содержит значения кроме 0 и 1"
    assert np.all(np.isfinite(temperature_c[active == 1])), "Внутри пород есть нечисловые значения"
    assert np.all(np.isnan(temperature_c[active == 0])), "Вне пород есть не-NaN значения"

    assert EPOCH_IDX_1 != EPOCH_IDX_2, "Выберите две разные эпохи"
    assert not ({EPOCH_IDX_1, EPOCH_IDX_2} == {0, len(ages_ma) - 1}), "Хотя бы одна эпоха должна быть промежуточной"

    print("=== ПРОВЕРКА ДАННЫХ ПРОЙДЕНА ===")
    print(f"Формы: x_m={x_m.shape}, z_m={z_m.shape}, ages_ma={ages_ma.shape}, temperature_c={temperature_c.shape}")

    chosen_epochs = [EPOCH_IDX_1, EPOCH_IDX_2]
    epoch_stats = {}
    control_pts = {}

    for k in chosen_epochs:
        act_k = active[k]
        temp_k = temperature_c[k]
        valid_t = temp_k[act_k == 1]
        epoch_stats[k] = {
            "age": float(ages_ma[k]),
            "active_count": int(np.sum(act_k == 1)),
            "t_min": float(np.min(valid_t)),
            "t_max": float(np.max(valid_t)),
        }
        control_pts[k] = find_control_points(act_k, temp_k, x_m, z_m, k)
        print(
            f"Эпоха k={k} ({ages_ma[k]:.1f} Ma): активных ячеек = {epoch_stats[k]['active_count']}, "
            f"T in [{epoch_stats[k]['t_min']:.2f}, {epoch_stats[k]['t_max']:.2f}] °C"
        )
        for lbl, pt in control_pts[k].items():
            print(
                f"  Точка {lbl}: k={pt['k']}, j={pt['j']}, i={pt['i']} -> "
                f"x={pt['x']:.1f} м, z={pt['z']:.1f} м, T={pt['T']:.2f} °C"
            )

    # 3. Согласование сетки и массива
    X, Z = np.meshgrid(x_m, z_m, indexing="xy")
    assert X.shape == (112, 46) and Z.shape == (112, 46)

    pt1 = control_pts[EPOCH_IDX_1]["A"]
    pt2 = control_pts[EPOCH_IDX_2]["C"]
    assert X[pt1["j"], pt1["i"]] == x_m[pt1["i"]] and Z[pt1["j"], pt1["i"]] == z_m[pt1["j"]]
    assert X[pt2["j"], pt2["i"]] == x_m[pt2["i"]] and Z[pt2["j"], pt2["i"]] == z_m[pt2["j"]]

    print(f"\nПроверка сетки: X.shape={X.shape}, Z.shape={Z.shape}, T_frame.shape={temperature_c[EPOCH_IDX_1].shape}")
    print(
        f"Пример ячейки (j={pt1['j']}, i={pt1['i']}): "
        f"X[j,i]={X[pt1['j'], pt1['i']]} == x_m[i]={x_m[pt1['i']]}, "
        f"Z[j,i]={Z[pt1['j'], pt1['i']]} == z_m[j]={z_m[pt1['j']]}"
    )

    # Отдельные замаскированные массивы (исходные не меняем)
    T_frames = {
        k: np.where(active[k] == 1, temperature_c[k], np.nan)
        for k in chosen_epochs
    }

    # Общие параметры осей и камеры
    x_lim = (float(x_m.min()), float(x_m.max()))
    z_lim = (float(z_m.min()), float(z_m.max()))
    t_lim = (17.0, 170.0)
    elev_main, azim_main = 28, -55
    text_outline = [pe.withStroke(linewidth=2.5, foreground="white")]

    # 4. Построение сравнения двух эпох (comparison.png и comparison.svg)
    fig = plt.figure(figsize=(18, 11), constrained_layout=True)

    for row_idx, k in enumerate(chosen_epochs):
        T_k = T_frames[k]
        age_k = ages_ma[k]
        pts = control_pts[k]

        # Столбец 1: 2D-карта pcolormesh
        ax_map = fig.add_subplot(2, 3, row_idx * 3 + 1)
        pcm = ax_map.pcolormesh(X, Z, T_k, shading="nearest", cmap="viridis", vmin=t_lim[0], vmax=t_lim[1])
        ax_map.set_xlim(x_lim)
        ax_map.set_ylim(z_lim)
        ax_map.invert_yaxis()
        ax_map.set_aspect("equal")
        ax_map.set_xlabel("x, м")
        ax_map.set_ylabel("z, м")
        ax_map.set_title(f"{age_k:.1f} Ma — Карта (pcolormesh)")
        fig.colorbar(pcm, ax=ax_map, label="Temperature, °C", shrink=0.8)

        for lbl, pt in pts.items():
            ax_map.scatter(pt["x"], pt["z"], color="red", edgecolors="white", s=45, zorder=5)
            ax_map.text(
                pt["x"], pt["z"], f" {lbl}", color="white", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.65, lw=0), zorder=6
            )

        # Столбец 2: 3D-поверхность plot_surface
        ax_surf = fig.add_subplot(2, 3, row_idx * 3 + 2, projection="3d")
        surf = ax_surf.plot_surface(
            X, Z, T_k,
            cmap="viridis",
            vmin=t_lim[0],
            vmax=t_lim[1],
            rcount=len(z_m),
            ccount=len(x_m),
            antialiased=True,
        )
        ax_surf.set_xlim(x_lim)
        ax_surf.set_ylim(z_lim)
        ax_surf.set_zlim(t_lim)
        ax_surf.set_box_aspect((1.2, 1.2, 0.8))
        ax_surf.view_init(elev=elev_main, azim=azim_main)
        ax_surf.set_xlabel("x, м")
        ax_surf.set_ylabel("z, м")
        ax_surf.set_zlabel("Temperature, °C")
        ax_surf.set_title(f"{age_k:.1f} Ma — Поверхность (surface)")
        fig.colorbar(surf, ax=ax_surf, label="Temperature, °C", shrink=0.7, pad=0.1)

        for lbl, pt in pts.items():
            ax_surf.scatter(pt["x"], pt["z"], pt["T"], color="red", s=45, depthshade=False, zorder=10)
            txt = ax_surf.text(pt["x"], pt["z"], pt["T"] + 5, lbl, color="darkred", fontweight="bold", zorder=11)
            txt.set_path_effects(text_outline)

        # Столбец 3: 3D-каркас plot_wireframe
        ax_wire = fig.add_subplot(2, 3, row_idx * 3 + 3, projection="3d")
        ax_wire.plot_wireframe(X, Z, T_k, rstride=1, cstride=1, color="teal", linewidth=0.5)
        ax_wire.set_xlim(x_lim)
        ax_wire.set_ylim(z_lim)
        ax_wire.set_zlim(t_lim)
        ax_wire.set_box_aspect((1.2, 1.2, 0.8))
        ax_wire.view_init(elev=elev_main, azim=azim_main)
        ax_wire.set_xlabel("x, м")
        ax_wire.set_ylabel("z, м")
        ax_wire.set_zlabel("Temperature, °C")
        ax_wire.set_title(f"{age_k:.1f} Ma — Каркас (wireframe)")

    fig.savefig(out_dir / "comparison.png", dpi=200)
    fig.savefig(out_dir / "comparison.svg")
    plt.close(fig)

    # 5. Два эксперимента с изображением
    # Эксперимент 1: Камера (camera.png)
    T_cam = T_frames[CAMERA_EPOCH_IDX]
    pts_cam = control_pts[CAMERA_EPOCH_IDX]
    age_cam = ages_ma[CAMERA_EPOCH_IDX]

    fig_cam = plt.figure(figsize=(14, 6), constrained_layout=True)
    views = [
        (12, -85, f"Ракурс 1: elev=12, azim=-85 ({age_cam:.1f} Ma)"),
        (42, -40, f"Ракурс 2: elev=42, azim=-40 ({age_cam:.1f} Ma)"),
    ]
    for idx, (el, az, title) in enumerate(views, start=1):
        ax = fig_cam.add_subplot(1, 2, idx, projection="3d")
        s = ax.plot_surface(
            X, Z, T_cam,
            cmap="viridis",
            vmin=t_lim[0],
            vmax=t_lim[1],
            rcount=len(z_m),
            ccount=len(x_m),
        )
        ax.set_xlim(x_lim)
        ax.set_ylim(z_lim)
        ax.set_zlim(t_lim)
        ax.set_box_aspect((1.2, 1.2, 0.8))
        ax.view_init(elev=el, azim=az)
        ax.set_xlabel("x, м")
        ax.set_ylabel("z, м")
        ax.set_zlabel("Temperature, °C")
        ax.set_title(title)
        fig_cam.colorbar(s, ax=ax, label="Temperature, °C", shrink=0.7, pad=0.1)
        for lbl, pt in pts_cam.items():
            ax.scatter(pt["x"], pt["z"], pt["T"], color="red", s=45, depthshade=False, zorder=10)
            txt = ax.text(pt["x"], pt["z"], pt["T"] + 5, lbl, color="darkred", fontweight="bold", zorder=11)
            txt.set_path_effects(text_outline)


    fig_cam.savefig(out_dir / "camera.png", dpi=200)
    plt.close(fig_cam)

    # Эксперимент 2: Ошибочная обработка пропусков (mask_error.png)
    T_zero = np.where(active[CAMERA_EPOCH_IDX] == 1, temperature_c[CAMERA_EPOCH_IDX], 0.0)
    err_lim = (0.0, 170.0)

    jb_ref = pts_cam["B"]["j"]
    same_row_inactive = np.where(active[CAMERA_EPOCH_IDX, jb_ref, :] == 0)[0]
    if len(same_row_inactive) > 0:
        j_inact, i_inact = jb_ref, int(same_row_inactive[0])
    else:
        inactive_j, inactive_i = np.where(active[CAMERA_EPOCH_IDX] == 0)
        j_inact, i_inact = int(inactive_j[0]), int(inactive_i[0])

    print(
        f"\nНеактивная ячейка для эксперимента с маской: k={CAMERA_EPOCH_IDX}, j={j_inact}, i={i_inact} -> "
        f"x={x_m[i_inact]:.1f} м, z={z_m[j_inact]:.1f} м, исходное T={T_cam[j_inact, i_inact]}, "
        f"подставленное T={T_zero[j_inact, i_inact]}"
    )

    fig_err = plt.figure(figsize=(14, 6), constrained_layout=True)
    panels = [
        (T_cam, f"Корректный вариант: вне области T = NaN ({age_cam:.1f} Ma)"),
        (T_zero, "Ошибочный вариант: вне области T = 0"),
    ]
    for idx, (arr, title) in enumerate(panels, start=1):
        ax = fig_err.add_subplot(1, 2, idx, projection="3d")
        s = ax.plot_surface(
            X, Z, arr,
            cmap="viridis",
            vmin=err_lim[0],
            vmax=err_lim[1],
            rcount=len(z_m),
            ccount=len(x_m),
        )
        ax.set_xlim(x_lim)
        ax.set_ylim(z_lim)
        ax.set_zlim(err_lim)
        ax.set_box_aspect((1.2, 1.2, 0.8))
        ax.view_init(elev=elev_main, azim=azim_main)
        ax.set_xlabel("x, м")
        ax.set_ylabel("z, м")
        ax.set_zlabel("Temperature, °C")
        ax.set_title(title)
        fig_err.colorbar(s, ax=ax, label="Temperature, °C", shrink=0.7, pad=0.1)

        if idx == 2:
            ax.scatter(x_m[i_inact], z_m[j_inact], 0.0, color="red", s=55, depthshade=False, zorder=10)
            txt = ax.text(x_m[i_inact], z_m[j_inact], 10.0, "Ложный T=0", color="darkred", fontweight="bold", zorder=11)
            txt.set_path_effects(text_outline)

    fig_err.savefig(out_dir / "mask_error.png", dpi=200)
    plt.close(fig_err)

    # 6. Анимация всех 18 эпох от 200 до 0 Ma (thermal_history.gif)
    order = np.argsort(ages_ma)[::-1]

    fig_gif = plt.figure(figsize=(13, 5.8))
    fig_gif.subplots_adjust(top=0.84, bottom=0.12, left=0.07, right=0.95, wspace=0.25)
    ax_gif_2d = fig_gif.add_subplot(1, 2, 1)
    ax_gif_3d = fig_gif.add_subplot(1, 2, 2, projection="3d")

    first_k = order[0]
    T_first = np.where(active[first_k] == 1, temperature_c[first_k], np.nan)
    pcm_init = ax_gif_2d.pcolormesh(X, Z, T_first, shading="nearest", cmap="viridis", vmin=t_lim[0], vmax=t_lim[1])
    fig_gif.colorbar(pcm_init, ax=ax_gif_2d, label="Temperature, °C", shrink=0.8)

    surf_init = ax_gif_3d.plot_surface(
        X, Z, T_first, cmap="viridis", vmin=t_lim[0], vmax=t_lim[1], rcount=len(z_m), ccount=len(x_m)
    )
    fig_gif.colorbar(surf_init, ax=ax_gif_3d, label="Temperature, °C", shrink=0.7, pad=0.1)

    def update(frame_idx):
        k = order[frame_idx]
        T_curr = np.where(active[k] == 1, temperature_c[k], np.nan)
        age_curr = ages_ma[k]

        ax_gif_2d.clear()
        ax_gif_2d.pcolormesh(X, Z, T_curr, shading="nearest", cmap="viridis", vmin=t_lim[0], vmax=t_lim[1])
        ax_gif_2d.set_xlim(x_lim)
        ax_gif_2d.set_ylim(z_lim)
        ax_gif_2d.invert_yaxis()
        ax_gif_2d.set_aspect("equal")
        ax_gif_2d.set_xlabel("x, м")
        ax_gif_2d.set_ylabel("z, м")
        ax_gif_2d.set_title(f"2D-карта — {age_curr:.1f} Ma")

        ax_gif_3d.clear()
        ax_gif_3d.plot_surface(
            X, Z, T_curr,
            cmap="viridis",
            vmin=t_lim[0],
            vmax=t_lim[1],
            rcount=len(z_m),
            ccount=len(x_m),
        )
        ax_gif_3d.set_xlim(x_lim)
        ax_gif_3d.set_ylim(z_lim)
        ax_gif_3d.set_zlim(t_lim)
        ax_gif_3d.set_box_aspect((1.2, 1.2, 0.8))
        ax_gif_3d.view_init(elev=elev_main, azim=azim_main)
        ax_gif_3d.set_xlabel("x, м")
        ax_gif_3d.set_ylabel("z, м")
        ax_gif_3d.set_zlabel("Temperature, °C")
        ax_gif_3d.set_title(f"3D-поверхность — {age_curr:.1f} Ma")

        fig_gif.suptitle(f"Термическая история: {age_curr:.1f} Ma (кадр {frame_idx + 1}/18)", fontsize=13)

    anim = FuncAnimation(fig_gif, update, frames=len(order), interval=500, repeat=True)
    anim.save(out_dir / "thermal_history.gif", writer=PillowWriter(fps=2))
    plt.close(fig_gif)

    # 7. Данные для пункта 7 в answers.md
    both_active_j, both_active_i = np.where((active[EPOCH_IDX_1] == 1) & (active[EPOCH_IDX_2] == 1))
    j_cmp, i_cmp = int(both_active_j[len(both_active_j) // 2]), int(both_active_i[len(both_active_i) // 2])
    t1_cmp = float(temperature_c[EPOCH_IDX_1, j_cmp, i_cmp])
    t2_cmp = float(temperature_c[EPOCH_IDX_2, j_cmp, i_cmp])

    print(
        f"\nОбщая активная ячейка для сравнения двух эпох: "
        f"j={j_cmp}, i={i_cmp} (x={x_m[i_cmp]:.1f} м, z={z_m[j_cmp]:.1f} м)"
    )
    print(f"  T_первой (k={EPOCH_IDX_1}) = {t1_cmp:.2f} °C")
    print(f"  T_второй (k={EPOCH_IDX_2}) = {t2_cmp:.2f} °C")
    print(f"  Разность T_второй - T_первой = {t2_cmp - t1_cmp:+.2f} °C")
    print(f"\nВсе файлы успешно сохранены в: {out_dir}")


if __name__ == "__main__":
    main()
