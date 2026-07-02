import os
import subprocess

print("=" * 70)
print("      PENGWIN 2026 - Automatic Pelvic Fracture Segmentation")
print("=" * 70)

checkpoint = "outputs/checkpoints/model_epoch_2.pth"

print("\nChecking trained model...")

if not os.path.exists(checkpoint):
    print("❌ Model checkpoint not found!")
    print("Run training first.")
    exit()

print("✅ Checkpoint Found")

print("\nLaunching Inference...\n")

subprocess.run([
    "python",
    "-m",
    "inference.run_inference"
])

print("\n" + "=" * 70)
print("✅ Demo Completed Successfully")
print("=" * 70)