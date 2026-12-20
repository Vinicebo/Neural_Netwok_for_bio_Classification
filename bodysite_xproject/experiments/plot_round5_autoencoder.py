"""Schematic of the three autoencoders (round 5, Task 7), drawn like fig_methods_validation.

    outputs/round5/fig_autoencoder_variants.png

M0 plain autoencoder, M1 with a study adversary (gradient reversal), M2 with the decoder
conditioned on the study one-hot. Boxes are the encoder, latent, decoder and adversary; the
vermillion boxes mark where the study label enters. Sizes are those of
experiments/dl_denoise_prototype.py and dl_extended.py (defaults). There is no diffusion
model anywhere: these are ordinary autoencoders.

Run from bodysite_xproject/:
    python experiments/plot_round5_autoencoder.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from plot_round3_explainers import BLUE, GREY, SKY, VERM, academic_style  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "round5"
N_GENERA, N_STUDIES = 4593, 111
LIGHT_VERM = "#F6D5C3"


def box(ax, xc, yc, w, h, text, face, edge, color="black", size=9, bold=False):
    ax.add_patch(Rectangle((xc - w / 2, yc - h / 2), w, h, facecolor=face, edgecolor=edge,
                           linewidth=1.2))
    ax.text(xc, yc, text, ha="center", va="center", fontsize=size, color=color,
            fontweight="bold" if bold else "normal", linespacing=1.3)


def arrow(ax, xy_from, xy_to, color="#444444"):
    ax.annotate("", xy=xy_to, xytext=xy_from,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.2, shrinkA=0, shrinkB=0))


def panel(ax, kind):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10.6)
    ax.axis("off")
    title, sub = {
        "M0": ("M0  Plain autoencoder", "No study information (the control)"),
        "M1": ("M1  Study adversary", "Gradient reversal pushes the study out of z"),
        "M2": ("M2  Study-conditioned decoder", "The decoder is told the study (scVI-style)"),
    }[kind]
    ax.text(0.0, 10.25, title, fontsize=11.5, fontweight="bold", va="center")
    ax.text(0.0, 9.65, sub, fontsize=9.5, style="italic", va="center")

    xc, w = 3.2, 6.1
    ys = {"in": 8.45, "enc": 6.85, "z": 5.25, "dec": 3.65, "out": 2.05}
    box(ax, xc, ys["in"], w, 0.95, f"Input x: {N_GENERA:,} genera\nlog1p(counts / depth × 10⁴)",
        "white", GREY)
    box(ax, xc, ys["enc"], w, 0.75, f"Encoder  {N_GENERA:,} → 512 → 128 → 32", SKY, "white")
    box(ax, xc, ys["z"], 2.6, 0.75, "Latent z (32)", BLUE, "white", color="white", bold=True)
    dec_in = "32 + study" if kind == "M2" else "32"
    box(ax, xc, ys["dec"], w, 0.75, f"Decoder  {dec_in} → 128 → 512 → {N_GENERA:,}", SKY,
        "white")
    box(ax, xc, ys["out"], w, 0.95, "Reconstruction x̂\nloss: mean squared error (x̂, x)",
        "white", GREY)
    for a, b in [("in", "enc"), ("enc", "z"), ("z", "dec"), ("dec", "out")]:
        arrow(ax, (xc, ys[a] - (0.48 if a in ("in", "out") else 0.38)),
              (xc, ys[b] + (0.48 if b in ("in", "out") else 0.38)))

    if kind == "M1":
        box(ax, 8.35, ys["z"], 3.0, 0.95, "Adversary\n32 → 128 → study", LIGHT_VERM, VERM)
        arrow(ax, (xc + 1.3, ys["z"]), (8.35 - 1.5, ys["z"]))
        ax.text((xc + 1.3 + 8.35 - 1.5) / 2, ys["z"] + 0.42, "gradient\nreversal (−λ)",
                ha="center", va="bottom", fontsize=8.5, color="#333333", linespacing=1.2)
        box(ax, 8.35, ys["z"] + 1.75, 3.0, 0.75, "Study label", VERM, VERM, color="white",
            bold=True)
        arrow(ax, (8.35, ys["z"] + 1.75 - 0.38), (8.35, ys["z"] + 0.48), color=VERM)
        ax.text(8.35, ys["z"] - 0.75, "cross-entropy:\nadversary guesses\nthe study",
                ha="center", va="top", fontsize=8.5, color="#333333", linespacing=1.2)
    if kind == "M2":
        box(ax, 8.35, (ys["z"] + ys["dec"]) / 2, 3.0, 0.95,
            f"Study one-hot\n({N_STUDIES} studies)", VERM, VERM, color="white", bold=True)
        ax.annotate("", xy=(xc + w / 2, ys["dec"]), xytext=(8.35, (ys["z"] + ys["dec"]) / 2 - 0.48),
                    arrowprops=dict(arrowstyle="-|>", color=VERM, lw=1.2,
                                    connectionstyle="angle,angleA=-90,angleB=0"))
        ax.text(8.35, ys["dec"] - 0.55, "concatenated\nto z", ha="center", va="top",
                fontsize=8.5, color="#333333", linespacing=1.2)

    caption = {
        "M0": "Only the reconstruction loss. Whatever\nseparates studies stays in z.",
        "M1": "λ = 0.3 and 1 in round 4; 0.03 with a\nwarm-up in round 5 (also a site-conditional\n"
              "adversary that sees the body site).",
        "M2": "The decoder gets the study, so z need not\ncarry it. The encoder never sees the "
              "study,\nso it applies to studies it has not seen.",
    }[kind]
    ax.text(0.0, 0.75, caption, fontsize=9, va="center", linespacing=1.4)


def main():
    academic_style()
    OUT.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.4))
    for ax, kind in zip(axes, ["M0", "M1", "M2"]):
        panel(ax, kind)
    fig.legend(handles=[Rectangle((0, 0), 1, 1, facecolor=SKY, label="network layers"),
                        Rectangle((0, 0), 1, 1, facecolor=BLUE, label="latent space"),
                        Rectangle((0, 0), 1, 1, facecolor=VERM, label="study label enters here")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.text(0.5, 0.955, "Pre-training: 52,826 samples, no body-site labels. Evaluation: random "
             "forest on z (47,382 labelled samples) with LOPO, mixed 5-fold and study control.",
             ha="center", fontsize=9, color="#444444")
    fig.subplots_adjust(left=0.02, right=0.99, top=0.9, bottom=0.1, wspace=0.1)
    path = OUT / "fig_autoencoder_variants.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"[plot] {path}")


if __name__ == "__main__":
    main()
