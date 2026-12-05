"""Render figures from archived BSPC tables and the paired contrast output."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    read = lambda name: pd.read_csv(args.data / (name + ".csv"))
    plt.rcParams.update({"font.family": "serif", "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    colors = ["#253c59", "#873b36", "#47634a"]
    reps = ["fixed_log_expression", "target_cohort_adaptive_zscore", "single_sample_rank"]
    names = ["Unadjusted", "Target Z", "Rank"]
    models = ["elastic_net", "svm_rbf", "xgboost"]
    learners = ["Elastic Net", "RBF-SVM", "XGBoost"]
    metrics = read("metrics")
    primary = metrics[(metrics.design == "TCGA_to_GEO") & metrics.model.isin(models)]
    macro = primary.groupby(["representation", "model"]).mean(numeric_only=True)
    tuning = read("tuning_results")
    tuning = tuning[tuning.design == "TCGA_to_GEO"].groupby(["representation", "model"]).cv_auroc.max()
    args.output.mkdir(parents=True, exist_ok=True)

    def panels(n, cols=2, height=3):
        return plt.subplots((n + cols - 1)//cols, cols, figsize=(7.3, height),
                            layout="constrained", squeeze=False)

    def save(fig, axes, name):
        for i, ax in enumerate(axes.flat):
            title = ax.get_title()
            ax.set_title("", loc="center")
            ax.set_title(chr(65+i) + "   " + title, loc="left")
        for ext in ["pdf", "png"]:
            fig.savefig(args.output / f"{name}.{ext}", dpi=400)
        plt.close(fig)

    fig, axes = panels(4, height=5.4)
    a,b,c,d = axes.flat
    manifest = read("cohort_manifest")
    a.barh(manifest.cohort, manifest.mss, color=".77", label="MSS")
    a.barh(manifest.cohort, manifest.msi, left=manifest.mss, color=colors[1], label="MSI")
    a.set_xlabel("Tumours")
    a.legend(frameon=False)
    b.set_axis_off()
    b.set_title("Development and external prediction")
    xstarts = [.02, .36, .70]
    width = .28
    for y, label, color, fill, steps in [
        (.63, "TCGA-COAD · RNA-seq", colors[0], "#edf2f7",
         ["Represent\nexpression", "Screen genes\nTune learners", "Refit model\nLock threshold"]),
        (.18, "Five GEO cohorts · microarray", colors[2], "#edf3ee",
         ["Map probes\nAlign genes", "Apply same\nrepresentation", "Predict with\nfrozen model"]),
    ]:
        b.text(.02,y+.22,label,color=color,transform=b.transAxes,weight="bold",fontsize=8)
        for j,(x,step) in enumerate(zip(xstarts,steps)):
            b.add_patch(Rectangle((x,y),width,.18,transform=b.transAxes,
                                  facecolor=fill,edgecolor=color,lw=.65))
            b.text(x+width/2,y+.09,step,ha="center",va="center",transform=b.transAxes,fontsize=7)
            if j<2:
                b.annotate("",xy=(xstarts[j+1]-.009,y+.09),
                           xytext=(x+width+.009,y+.09),xycoords="axes fraction",
                           arrowprops={"arrowstyle":"->","lw":.8,"color":color})
    b.annotate("",xy=(.84,.37),xytext=(.84,.62),xycoords="axes fraction",
               arrowprops={"arrowstyle":"->","lw":.9,"color":".3"})
    b.text(.81,.52,"Model and\nthreshold",ha="right",va="center",
           transform=b.transAxes,fontsize=7,color=".25")
    b.text(.02,.06,"GEO labels used for evaluation",transform=b.transAxes,fontsize=7,color=".25")
    for i, m in enumerate(models):
        for j, r in enumerate(reps):
            c.plot([0,1],[tuning[r,m], macro.loc[(r,m),"auroc"]], color=colors[i],
                   marker=["o","s","^"][j], ls=["-","--",":"][j],
                   label=learners[i] if j == 0 else None)
            rows = primary[(primary.model == m) & (primary.representation == r)]
            d.scatter(rows.cohort, rows.auroc-tuning[r,m], c=colors[i], s=15,
                      marker=["o","s","^"][j])
    c.set(xticks=[0,1], xticklabels=["Selected CV","External macro"], ylabel="AUROC")
    c.legend(frameon=False)
    d.axhline(0,color=".5",lw=.7)
    d.set_ylabel("External minus selected CV AUROC")
    d.tick_params(axis="x",rotation=35)
    save(fig,axes,"Figure_1")

    fig,axes=panels(4,height=5.4)
    a,b,c,d=axes.flat
    matrix=np.array([[macro.loc[(r,m),"auroc"] for m in models] for r in reps])
    a.imshow(matrix,vmin=.5,vmax=1,cmap="Greys",aspect="auto")
    for i,j in np.ndindex(matrix.shape):
        a.text(j,i,f"{matrix[i,j]:.3f}",ha="center",va="center",
               color="white" if matrix[i,j]>.83 else "black")
    a.set(xticks=range(3),xticklabels=learners,yticks=range(3),yticklabels=names)
    for j,m in enumerate(models):
        b.plot(names,matrix[:,j],marker="o",color=colors[j],label=learners[j])
    b.set_ylabel("Macro AUROC")
    b.legend(frameon=False)
    effects=read("paired_effects")
    for i,m in enumerate(models):
        row=effects[(effects.cohort=="macro") & (effects.metric=="auroc") &
                    (effects.contrast==f"single_sample_rank - fixed_log_expression | {m}")].iloc[0]
        c.hlines(i,row.lower,row.upper,color=colors[i])
        c.scatter(row.estimate,i,color=colors[i])
    c.axvline(0,color=".5",lw=.7)
    c.set(yticks=range(3),yticklabels=learners,xlabel="Rank minus unadjusted AUROC")
    control=read("fixed_feature_control_metrics")
    control=control[(control.model=="svm_rbf") & (control.representation==reps[2])]
    baseline=primary[(primary.model=="svm_rbf") & (primary.representation==reps[2])]
    for cohort, group in control.groupby("cohort"):
        orig=baseline[baseline.cohort==cohort]
        if len(orig):
            d.plot([0,1],[orig.auroc.iloc[0],group.auroc.iloc[0]],"o-",ms=3,label=cohort)
    d.set(xticks=[0,1],xticklabels=["Specific panel","Shared panel"],ylabel="Rank-SVM AUROC")
    d.legend(frameon=False,fontsize=6)
    save(fig,axes,"Figure_2")

    fig,axes=panels(4,height=5.7)
    a,b,c,d=axes.flat
    pca=read("source_pca_coordinates")
    for ax,rep,name in zip([a,b],[reps[0],reps[2]],[names[0],names[2]]):
        for i,(co,g) in enumerate(pca[pca.representation==rep].groupby("cohort")):
            ax.scatter(g.pc1,g.pc2,s=6,alpha=.65,marker=["o","s","^","v","D","x"][i],label=co)
        ax.set(title=name,xlabel="PC1",ylabel="PC2")
    b.legend(frameon=False,ncol=2,fontsize=6)
    source=read("source_classifier_stratified")
    source_cells = []
    for stratum in ["MSS", "MSI"]:
        rows = source[source.label_stratum == stratum].set_index("representation")
        source_cells.append([f"{stratum} (n={rows.n.iloc[0]})",
                             *[f"{rows.loc[rep,'source_balanced_accuracy']:.2%}"
                               for rep in [reps[0],reps[2]]]])
    c.set_axis_off()
    c.set_title("Can the cohort still be identified?")
    t = c.table(cellText=source_cells, colLabels=["Stratum","Unadjusted","Rank"],
                cellLoc="center", bbox=[0,.30,1,.55], edges="horizontal")
    t.auto_set_font_size(False)
    t.set_fontsize(8)
    c.text(.02,.15,"Six-cohort balanced accuracy · chance = 16.67%", transform=c.transAxes)
    concordance = read("phenotype_concordance").query("subset == 'all'")
    for rep, label, marker, offset in [("unadjusted","Unadjusted","o",-.08),
                                        ("rank","Rank","s",.08)]:
        g = concordance[concordance.representation == rep].sort_values("cohort")
        d.scatter(np.arange(len(g))+offset,g.spearman,marker=marker,label=label)
    d.set(ylim=(0,1),ylabel="Spearman correlation of gene effects",
          xticks=np.arange(len(g)),xticklabels=g.cohort)
    d.tick_params(axis="x",rotation=35)
    d.legend(frameon=False)
    save(fig,axes,"Figure_3")

    fig,axes=panels(4,height=5.1)
    a,b,c,f=axes.flat
    for ax,file,title in [(a,"rank_svm_kernel_distribution","TCGA development"),
                          (b,"rank_svm_loco_kernel_distribution","GEO development")]:
        for key,g in read(file).groupby("kernel_type"):
            z=np.sort(g.log_kernel_similarity.dropna())
            within = "within" in key
            ax.step(z,np.arange(1,len(z)+1)/len(z),lw=1,
                    color=colors[0 if within else 1], ls="-" if within else "--",
                    label="Within development set" if within else "Development to external")
        ax.set(title=title,xlabel="Log kernel similarity",ylabel="Empirical CDF")
        ax.legend(frameon=False,fontsize=6)
    for key, group in read("rank_svm_kernel_distribution").groupby("kernel_type"):
        distance = np.sort(np.sqrt(-group.log_kernel_similarity / group.gamma))
        within = "within" in key
        c.step(distance,np.arange(1,len(distance)+1)/len(distance),
               color=colors[0 if within else 1],ls="-" if within else "--")
    c.set(xlabel="Standardized Euclidean distance",ylabel="Empirical CDF",
          title="TCGA pairwise distances")
    g=metrics[(metrics.model=="svm_rbf") & (metrics.representation==reps[2]) &
              metrics.design.isin(["TCGA_to_GEO", "GEO_LOCO"])]
    for co,z in g.groupby("cohort"):
        z=z.set_index("design").reindex(["TCGA_to_GEO","GEO_LOCO"])
        f.plot([0,1],z.auroc,"o-",ms=3,label=co)
    f.set(xticks=[0,1],xticklabels=["TCGA → GEO","GEO LOCO"],ylabel="External AUROC")
    f.legend(frameon=False,fontsize=6)
    save(fig,axes,"Figure_4")

    article_curves = Path(__file__).with_name("calibration_curves.csv")
    curves = pd.read_csv(article_curves) if article_curves.exists() else read("calibration_curves")
    ycol="smoothed_observed_probability"
    curves=curves[(curves.design=="TCGA_to_GEO") & (curves.model=="elastic_net") &
                  curves.representation.isin([reps[0],reps[2]])]
    def calibration(ax, cohort):
        ax.plot([0,1],[0,1],":",color=".5")
        for rep,g in curves[curves.cohort==cohort].groupby("representation"):
            ax.plot(g.predicted_probability,g[ycol],label=names[reps.index(rep)])
        ax.set(title=cohort,xlabel="Predicted probability",ylabel="Smoothed observed fraction",
               xlim=(0,1),ylim=(0,1))

    fig,axes=panels(4,height=5.4)
    a,b,c,d=axes.flat
    for j,m in enumerate(models):
        z=macro.xs(m,level="model").loc[reps]
        a.scatter(z.auroc,z.balanced_accuracy,c=colors[j],label=learners[j])
    original = baseline[["auroc", "balanced_accuracy"]].mean()
    shared = control.loc[control.design == "TCGA_to_GEO",
                         ["auroc", "balanced_accuracy"]].mean()
    a.annotate("", xy=tuple(shared), xytext=tuple(original),
               arrowprops={"arrowstyle": "->", "color": colors[1]})
    a.scatter(*shared, marker="D", facecolors="none", edgecolors=colors[1],
              label="Shared-panel rank-SVM")
    a.set(xlabel="Macro AUROC",ylabel="Macro locked balanced accuracy")
    a.legend(frameon=False)
    calibration(b,"GSE13294")
    b.legend(frameon=False)
    for rep,g in primary[primary.model=="elastic_net"].groupby("representation"):
        c.plot(g.cohort,g.brier,"o-",label=names[reps.index(rep)])
    c.set_ylabel("Elastic Net Brier score")
    c.tick_params(axis="x",rotation=35)
    c.legend(frameon=False)
    d.set_axis_off()
    d.set_title("Information used for prediction")
    d.text(.02,.88,"Elastic Net · equal weight per external cohort",
           transform=d.transAxes,fontsize=8,color=".25")
    inputs = ["Log expression", "Target-batch\nmean and SD", "Within-sample\ngene order"]
    cells = []
    for rep,name,input_label in zip(reps,names,inputs):
        row = macro.loc[(rep,"elastic_net")]
        cells.append([name,input_label,f"{row.brier:.3f}",f"{row.balanced_accuracy:.3f}"])
    table = d.table(cellText=cells,colLabels=["Representation","Input used","Brier","Locked BA"],
                    colWidths=[.28,.33,.15,.24],cellLoc="center",bbox=[0,.17,1,.63],
                    edges="horizontal")
    table.auto_set_font_size(False)
    table.set_fontsize(7.1)
    for (i,j),cell in table.get_celld().items():
        cell.set_edgecolor(".68")
        cell.set_linewidth(.55)
        if i == 0:
            cell.set_text_props(weight="bold")
        if i == 2 and j == 1:
            cell.set_text_props(color=colors[1],weight="bold")
    d.text(.02,.055,"Target-batch statistics use unlabelled samples.",transform=d.transAxes,
           fontsize=7,color=".25")
    save(fig,axes,"Figure_5")

    fig,axes=panels(5,cols=5,height=2)
    for ax,co in zip(axes.flat,sorted(curves.cohort.unique())):
        calibration(ax,co)
    axes.flat[0].legend(frameon=False,fontsize=6)
    save(fig,axes,"Figure_S1")
    fig,axes=panels(3,cols=3,height=2.7)
    for ax,metric in zip(axes.flat,["auroc","balanced_accuracy","brier_skill"]):
        for co,g in control.groupby("cohort"):
            orig=baseline[baseline.cohort==co]
            if len(orig):
                ax.plot([0,1],[orig[metric].iloc[0],g[metric].iloc[0]],"o-",ms=3,label=co)
        ax.set(xticks=[0,1],xticklabels=["Specific","Shared"],ylabel=metric.replace("_"," "))
    axes.flat[0].legend(frameon=False,fontsize=6)
    save(fig,axes,"Figure_S2")
    fig,axes=panels(2,height=2.9)
    a,b=axes.flat
    contributions=read("support_vector_distance_contributions")
    top=contributions[contributions.gene=="RPS11"].sort_values("cohort")
    a.scatter(top.cohort,100*top.fraction_total_squared_distance,color=colors[0])
    a.set(ylim=(99,100),ylabel="RPS11 share of squared distance (%)")
    a.tick_params(axis="x",rotation=40,labelsize=7)
    avg=contributions.groupby("gene").agg(scale=("discovery_scale","first"),
         share=("fraction_total_squared_distance","mean"))
    avg=avg[avg.share>0]
    b.scatter(avg.scale,avg.share,s=8,color=".4")
    r=avg.loc["RPS11"]
    b.annotate("RPS11",(r.scale,r.share),xytext=(8,-8),textcoords="offset points")
    b.set(xscale="log",yscale="log",xlabel="Discovery rank standard deviation",
          ylabel="Mean cohort distance share")
    save(fig,axes,"Figure_S3")


if __name__ == "__main__":
    main()
