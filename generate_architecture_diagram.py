import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

# Set up the canvas
fig, ax = plt.subplots(figsize=(14, 7))
ax.axis('off')

# Helper function to draw professional rounded boxes
def draw_box(ax, x, y, width, height, text, color):
    box = FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.1", 
                         ec="#333333", fc=color, lw=2)
    ax.add_patch(box)
    ax.text(x + width/2, y + height/2, text, ha='center', va='center', 
            fontsize=11, fontweight='bold', color="#111111", wrap=True)

# 1. Input Node
draw_box(ax, 0.5, 4, 2.5, 1.5, "Webcam / Camera\nInput Frame\n(Live Video Feed)", "#e0f7fa")

# 2. The Three Processing Engines
draw_box(ax, 4.5, 6.5, 3.8, 1.2, "Exposure Engine (Classical ML)\n61 Luminance/HSV Features\nRandom Forest Classifier", "#fff9c4")
draw_box(ax, 4.5, 4.15, 3.8, 1.2, "Blur Engine (Classical ML)\n5 Spatial Variance Features\nRandom Forest Classifier", "#ffe0b2")
draw_box(ax, 4.5, 1.8, 3.8, 1.2, "Composition Engine (Deep Learning)\nEfficientNetB0 Binary Model\nStrict Inference Mode", "#c8e6c9")

# 3. The Aggregation Node
draw_box(ax, 9.8, 4.15, 2.8, 1.5, "Decision Matrix &\nSmart Guidance Algorithm\n(Rule of Thirds)", "#e1bee7")

# 4. Output Node
draw_box(ax, 14.0, 4.15, 2.2, 1.5, "Final Output\n(Real-Time UI Overlay)", "#ffccbc")

# --- Draw Connecting Arrows ---
arrow_props = dict(facecolor='#333333', width=2, headwidth=8, headlength=10, shrink=0.05)

# Input to Engines
ax.annotate('', xy=(4.5, 7.1), xytext=(3.0, 4.9), arrowprops=arrow_props)
ax.annotate('', xy=(4.5, 4.75), xytext=(3.0, 4.75), arrowprops=arrow_props)
ax.annotate('', xy=(4.5, 2.4), xytext=(3.0, 4.6), arrowprops=arrow_props)

# Engines to Decision Matrix
ax.annotate('', xy=(9.8, 4.9), xytext=(8.3, 7.1), arrowprops=arrow_props)
ax.annotate('', xy=(9.8, 4.75), xytext=(8.3, 4.75), arrowprops=arrow_props)
ax.annotate('', xy=(9.8, 4.6), xytext=(8.3, 2.4), arrowprops=arrow_props)

# Decision Matrix to Output
ax.annotate('', xy=(14.0, 4.9), xytext=(12.6, 4.9), arrowprops=arrow_props)

# Title and Formatting
plt.title('Proposed Real-Time Photography Guidance System Architecture', fontsize=16, fontweight='bold', pad=20)
plt.xlim(0, 16.5)
plt.ylim(0, 9)
plt.tight_layout()

# Save the high-resolution image
plt.savefig('system_architecture.png', dpi=300, bbox_inches='tight')
print("[SUCCESS] Architecture diagram saved as 'system_architecture.png'")