import glob
import logging
import os

# Logging Setup
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("Hermes")

def generate_yolo_annotation(image_path, class_id=14):
    """
    Generates a placeholder YOLO annotation for an image.
    Since Hermes refines low-confidence detections, for now we assume
    the detection was roughly centered or we take the whole image as ROI
    if no coordinate metadata was stored.

    YOLO Format: <object-class> <x_center> <y_center> <width> <height>
    (All values normalized 0.0 to 1.0)
    """
    txt_path = os.path.splitext(image_path)[0] + ".txt"

    # Default: A box covering 80% of the center
    # In a real scenario, you'd extract the actual box from the filename
    # or a metadata sidecar file.
    annotation = f"{class_id} 0.5 0.5 0.8 0.8\n"

    with open(txt_path, "w") as f:
        f.write(annotation)
    return txt_path

def process_snapshots(directory="snapshots"):
    logger.info(f"Hermes is scanning {directory} for new data...")
    images = glob.glob(os.path.join(directory, "*.jpg"))

    if not images:
        logger.info("No new snapshots found.")
        return

    processed_count = 0
    for img in images:
        txt_path = os.path.splitext(img)[0] + ".txt"
        if not os.path.exists(txt_path):
            generate_yolo_annotation(img)
            processed_count += 1

    logger.info(f"Hermes finished. Generated {processed_count} new annotations.")
    logger.info("Data is ready for fine-tuning in YOLO format.")

if __name__ == "__main__":
    process_snapshots()
