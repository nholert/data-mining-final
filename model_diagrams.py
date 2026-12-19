"""Make slide-ready model walkthroughs from cached screenshots and saved test predictions.

Default: no training. --reconstruct additionally refits ONLY the selected PCA and AE
representations to show their reconstructed images, using the previous run configuration.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures" / "model_diagrams"
INK, MUTED, BLUE, TEAL, GOLD, PURPLE = "#263943", "#566B75", "#356F8D", "#227D89", "#D49300", "#785C9D"
PANEL, BORDER = "#F1F5F6", "#CBD7DC"
MODELS = ["Majority", "Raw pixels + LR", "PCA + LR", "AE + LR", "CNN"]
LABELS = {"hostile_present": "Hostile mob", "drop_off": "Fall hazard", "lava": "Lava"}
DEFAULT_EXAMPLE = "KAIROS/MakeWaterfall/seed_91255/frames_webp/000015.webp"


def make_fig(title, subtitle=None, height=4.8):
    f = plt.figure(figsize=(13, height), facecolor="white")
    f.text(.035, .93, title, fontsize=23, weight="bold", color=INK, va="top")
    if subtitle:
        f.text(.035, .83, subtitle, fontsize=12, color=MUTED, va="top")
    return f


def text(f, x, y, s, size=14, color=INK, bold=False):
    f.text(x, y, s, ha="center", va="center", fontsize=size, color=color,
           weight="bold" if bold else "normal", linespacing=1.3)


def box(f, x, y, w, h, title, detail="", color=TEAL):
    f.add_artist(FancyBboxPatch((x, y), w, h, transform=f.transFigure,
                               boxstyle="round,pad=0.006,rounding_size=0.014",
                               facecolor=PANEL, edgecolor=BORDER, linewidth=1.1, zorder=1))
    text(f, x+w/2, y+h*.66 if detail else y+h/2, title, 14, color, True)
    if detail:
        text(f, x+w/2, y+h*.30, detail, 11, MUTED)


def arrow(f, x1, y1, x2, y2):
    f.add_artist(FancyArrowPatch((x1, y1), (x2, y2), transform=f.transFigure,
                                 arrowstyle="-|>", mutation_scale=15, linewidth=1.6,
                                 color="#7D919A", zorder=2))


def panel_image(f, arr, x, y, w, h, caption, cmap=None):
    ax = f.add_axes([x,y,w,h])
    ax.imshow(arr, interpolation="nearest", cmap=cmap)
    ax.set_axis_off()
    text(f, x+w/2, y-.046, caption, 11, MUTED)
    return ax


def score(f, row, model, x=.815, y=.34, w=.15, h=.24):
    p = float(row[f"score_{model}"])
    pred = int(row[f"prediction_{model}"])
    title = "DANGER" if pred else "SAFE"
    color = "#B65530" if pred else "#39743D"
    box(f, x,y,w,h,title,f"Score: {p:.3f}",color)


def save(f, filename, footer="CraftSight held-out test screenshot • scores from the saved experiment"):
    f.text(.5, .035, footer, ha="center", fontsize=10, color=MUTED)
    path = OUT / filename
    f.savefig(path, dpi=180, facecolor="white")
    plt.close(f)
    print(f"Saved {path}", flush=True)


def label(row):
    names = [name for key,name in LABELS.items() if int(row.get("label_"+key,0)) == 1]
    return ", ".join(names) if names else "No selected hazard"


def image(row, cfg):
    p = ROOT / "data" / "cache" / cfg["revision"] / row.file_name
    with Image.open(p) as im:
        return np.array(im.convert("RGB").resize(tuple(cfg["image_width_height"]), Image.Resampling.BILINEAR))


def reconstruct(cfg, row, sample):
    # Refit only the PCA representation and the one selected autoencoder, not the CNN
    # or the entire model comparison. Compare the reconstructed embedding's LR score
    # with the saved score as a check that the deterministic rerun agrees.
    import torch
    from sklearn.decomposition import PCA
    from data_loader import load_metadata, sample_metadata, load_images
    from models import train_autoencoder, encode, logistic, probability
    torch.set_num_threads(4)
    device = torch.device("cuda" if cfg["device"] == "cuda" and torch.cuda.is_available() else "cpu")
    meta = sample_metadata(load_metadata(cfg["revision"], cfg["hazards"]), cfg["caps"], cfg["seed"])
    print("Loading cached training and validation images for reconstruction examples...", flush=True)
    arrays = {s: load_images(meta[s], cfg["revision"], 8) for s in ("train","validation")}
    tr, va = [arrays[s].reshape(len(arrays[s]), -1) for s in ("train","validation")]
    y = meta["train"].danger.to_numpy(dtype=int)
    x = sample.reshape(1,-1).astype(np.float32)/255.0
    d = cfg["selected_dimensions"]["PCA + LR"]
    print("Refitting PCA...", flush=True)
    pca = PCA(n_components=max(cfg["dimensions"]), svd_solver="randomized", random_state=cfg["seed"])
    ztr = pca.fit_transform(tr)
    z = pca.transform(x)
    padded = np.zeros_like(z); padded[:,:d] = z[:,:d]
    pca_recon = pca.inverse_transform(padded)[0].reshape(sample.shape).clip(0,1)
    pca_score = probability(logistic(ztr[:,:d],y), z[:,:d])[0]
    d = cfg["selected_dimensions"]["AE + LR"]
    print(f"Refitting selected {d}-dimensional autoencoder ({cfg['ae_epochs']} epochs)...", flush=True)
    ae, _ = train_autoencoder(tr, va, d, cfg["ae_epochs"], device, cfg["seed"]+d)
    ztr, z = encode(ae,tr,device), encode(ae,x,device)
    with torch.no_grad():
        ae_recon = ae.decoder(torch.from_numpy(z).to(device))[0].cpu().numpy().reshape(sample.shape).clip(0,1)
    ae_score = probability(logistic(ztr,y), z)[0]
    for model, p in [("PCA + LR", pca_score), ("AE + LR", ae_score)]:
        original = float(row[f"score_{model}"])
        if not np.isclose(p,original,atol=.01):
            print(f"Warning: {model} refit score {p:.3f} differs from saved {original:.3f}; "
                  "reconstruction is labeled as a refit, prediction remains from the saved model.")
    return {"PCA + LR":pca_recon, "AE + LR":ae_recon}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--example", default=DEFAULT_EXAMPLE, help="Unique substring of a test screenshot path")
    ap.add_argument("--reconstruct", action="store_true", help="Refit selected PCA and AE to visualize reconstruction")
    args = ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    cfg = json.loads((ROOT/"results"/"run_config.json").read_text())
    df = pd.read_csv(ROOT/"results"/"test_predictions_private.csv")
    matches = df[df.file_name.str.contains(args.example,regex=False)]
    if len(matches) != 1:
        if args.example == DEFAULT_EXAMPLE and len(matches) == 0:
            matches = df[df.danger == 1].head(1)
        else:
            raise ValueError(f"--example must uniquely identify one test screenshot; got {len(matches)} matches")
    row = matches.iloc[0]
    sample = image(row,cfg)
    print(f"Example: {row.file_name} ({label(row)})", flush=True)
    recons = reconstruct(cfg,row,sample) if args.reconstruct else {}

    # Majority baseline: three actual examples, one constant output.
    f = make_fig("Majority baseline", "The image is ignored; the most common training label is always predicted.")
    examples = [row, df[df.label_drop_off==1].iloc[0], df[df.danger==0].iloc[0]]
    for j,r in enumerate(examples):
        xx=.06+j*.32
        panel_image(f,image(r,cfg),xx,.39,.25,.31,label(r))
        arrow(f,xx+.125,.31,xx+.125,.26)
        score(f,r,"Majority",xx+.05,.085,.15,.16)
    save(f,"01_majority_baseline.png")

    # Raw pixel vector: actual colors from the actual resized screenshot.
    f = make_fig("Raw pixels + logistic regression", "The image is flattened; a linear score and sigmoid produce a danger prediction.")
    panel_image(f,sample,.035,.31,.22,.37,f"Input: {label(row)}")
    arrow(f,.26,.51,.30,.51)
    box(f,.31,.31,.21,.37,"Flatten → vector","6,912 RGB values",BLUE)
    ax=f.add_axes([.329,.455,.172,.060]); ax.imshow(sample.reshape(-1,3)[:20][None,:,:]); ax.set_axis_off()
    text(f,.415,.375,"First 20 RGB pixels",9,MUTED)
    arrow(f,.53,.51,.57,.51)
    box(f,.58,.34,.18,.30,"Linear + sigmoid","σ(wᵀx + b)",TEAL)
    arrow(f,.77,.49,.81,.49)
    score(f,row,"Raw pixels + LR")
    save(f,"02_raw_pixel_logistic.png")

    # PCA and AE: learned embedding is the classifier input. Reconstructions, if requested,
    # are genuinely produced by representations refit under the saved configuration.
    for model, title, color, file in [("PCA + LR","PCA + logistic regression",GOLD,"03_pca_logistic.png"),
                                      ("AE + LR","Autoencoder + logistic regression",PURPLE,"04_autoencoder_logistic.png")]:
        d=cfg["selected_dimensions"][model]
        ae=model.startswith("AE")
        f=make_fig(title,"Learn a compressed representation without danger labels, then train logistic regression on it.")
        panel_image(f,sample,.035,.35,.205,.33,f"Input: {label(row)}")
        arrow(f,.245,.52,.28,.52)
        box(f,.285,.40,.19,.25,"Nonlinear encoder" if ae else "PCA projection",
            "6,912 → " + str(d) + " features",color)
        arrow(f,.48,.52,.51,.52)
        box(f,.515,.40,.13,.25,f"{d} features","Embedding",color)
        arrow(f,.65,.52,.675,.52)
        box(f,.68,.40,.12,.25,"Logistic","regression",TEAL)
        arrow(f,.805,.52,.835,.52)
        score(f,row,model,.84,.40,.125,.25)
        arrow(f,.58,.39,.58,.30)
        if model in recons:
            panel_image(f,recons[model],.515,.095,.13,.19,"Refit reconstruction")
        else:
            box(f,.495,.115,.17,.16,"Reconstruction","Decoder" if ae else "Inverse projection",color)
        text(f,.75,.21,"Not used by the classifier",11,MUTED)
        save(f,file, "CraftSight held-out example • saved prediction; " +
             ("reconstruction refit under the recorded settings" if model in recons else "representation pipeline shown schematically"))

    # CNN spatial example. The filter visualization is a teaching illustration, not an
    # invented learned activation. The real trained CNN result is the saved score.
    f=make_fig("Convolutional neural network", "Convolution preserves where visual patterns occur; pooling and a classifier produce the prediction.")
    ax=panel_image(f,sample,.035,.31,.22,.37,f"Input: {label(row)}")
    ax.add_patch(Rectangle((31.5,14.5),3,3,fill=False,edgecolor="#F7D35B",linewidth=2))
    arrow(f,.26,.51,.30,.51)
    patch=sample[15:18,32:35]
    panel_image(f,patch,.30,.40,.12,.22,"Example 3 × 3 patch")
    arrow(f,.43,.51,.47,.51)
    box(f,.48,.34,.17,.30,"Convolutions","Learn spatial\nfeature maps",BLUE)
    arrow(f,.66,.49,.70,.49)
    box(f,.71,.34,.10,.30,"Pool","+ linear\nclassifier",TEAL)
    arrow(f,.815,.49,.835,.49)
    score(f,row,"CNN",.84,.34,.125,.30)
    save(f,"05_cnn.png","Illustrative 3 × 3 patch; score is from the trained CNN. See Figure 3 for actual learned activation maps.")

    # One compact comparison for a single slide.
    f=make_fig("Same screenshot, different image representations", "The downstream classifier is logistic regression in all three pipelines.",5.6)
    panel_image(f,sample,.035,.36,.23,.34,f"Input: {label(row)}")
    for i,(model,desc,color) in enumerate([(MODELS[1],"6,912 raw pixel features",BLUE),
                                            (MODELS[2],f"{cfg['selected_dimensions'][MODELS[2]]} PCA features",GOLD),
                                            (MODELS[3],f"{cfg['selected_dimensions'][MODELS[3]]} AE features",PURPLE)]):
        yy=.17+(2-i)*.21
        arrow(f,.27,.53,.34,yy+.07)
        box(f,.35,yy,.25,.15,model.split(" + ")[0],desc,color)
        arrow(f,.61,yy+.075,.65,yy+.075)
        box(f,.66,yy,.14,.15,"Logistic regression","",TEAL)
        arrow(f,.81,yy+.075,.835,yy+.075)
        score(f,row,model,.84,yy,.125,.15)
    save(f,"06_representation_comparison.png")
    print(f"\nAll diagrams: {OUT}")


if __name__ == "__main__":
    main()
