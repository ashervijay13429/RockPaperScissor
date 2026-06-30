from ultralytics import YOLO

def main():
    model = YOLO("yolov8n.pt")

    model.train(
        data="RockPaperScissors-data/data.yaml",
        epochs=50,
        imgsz=512,
        batch=16,
        workers=0,
        device=0
    )

if __name__ == "__main__":
    main()