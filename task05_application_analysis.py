from pathlib import Path
import matplotlib.pyplot as plt
out=Path("outputs_task05"); out.mkdir(exist_ok=True)
domains=["Medical imaging","Image retrieval","Video events","Multimedia","VR","AR"]
ratings={"Input complexity":[4,2,4,4,5,4],"Compute demand":[5,2,4,3,5,4],"Real-time need":[2,3,5,3,5,5]}
with (out/"comparison.csv").open("w") as f:
 f.write("Domain,"+",".join(ratings)+"\n")
 for i,d in enumerate(domains): f.write(d+","+",".join(str(v[i]) for v in ratings.values())+"\n")
x=range(len(domains)); width=.24
fig,ax=plt.subplots(figsize=(10,5))
for j,(label,vals) in enumerate(ratings.items()): ax.bar([i+j*width for i in x],vals,width,label=label)
ax.set_xticks([i+width for i in x],domains); ax.set_ylim(0,6); ax.set_ylabel("Qualitative rating (1 low–5 high)")
ax.set_title("Illustrative CV application comparison"); ax.legend(); fig.tight_layout(); fig.savefig(out/"comparison.png",dpi=150); plt.close(fig)
report="""Medical imaging: preprocessing, registration and segmentation can flag regions for clinician review; models require modality-specific validation. Not a diagnostic tool.
Content-based retrieval: colour histograms, texture (LBP) and shape descriptors rank similar images; semantic meaning and viewpoint changes remain difficult.
Video analytics: frame differences, optical flow and tracking summarize motion/events; occlusion and lighting reduce reliability.
Multimedia: visual features and metadata support indexing, search and deduplication; annotation, storage and bias are concerns.
VR: pose tracking, SLAM and scene understanding support stable interaction; latency and drift are limitations.
AR: marker/feature/object tracking anchors virtual overlays; calibration and occlusion handling are essential.
Ratings in the chart are qualitative discussion aids, not measured benchmark results.
"""
(out/"analysis.txt").write_text(report); print(report)
