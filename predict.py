import sys
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms
from ultralytics import YOLO

CLASS_NAMES = ["mac", "non_mac"]
MODEL_PATH = "mac_classifier_best.pth"


def load_classifier(model_path: str, device: torch.device) -> nn.Module:
    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, len(CLASS_NAMES))
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def predict(image_path: str, model_path: str = MODEL_PATH) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classifier = load_classifier(model_path, device)
    yolo = YOLO("yolov8n.pt")

    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Görsel okunamadı: {image_path}")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    results = yolo(img_rgb, conf=0.3)[0]

    for box in results.boxes:
        if int(box.cls[0]) in [62, 63]:  # 62: tv/monitor, 63: laptop
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            crop = Image.fromarray(img_rgb[y1:y2, x1:x2])
            tensor = val_transforms(crop).unsqueeze(0).to(device)

            with torch.no_grad():
                probs = F.softmax(classifier(tensor), dim=1)[0]
                pred_idx = probs.argmax().item()
                label = f"{CLASS_NAMES[pred_idx]} %{probs[pred_idx].item()*100:.1f}"

            color = (0, 255, 0) if CLASS_NAMES[pred_idx] == "mac" else (0, 0, 255)
            cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, 3)
            cv2.putText(img_bgr, label, (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    output_path = "sonuc.jpg"
    cv2.imwrite(output_path, img_bgr)
    print(f"Sonuç kaydedildi: {output_path}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Kullanım: python predict.py <gorsel_yolu>")
        sys.exit(1)
    predict(sys.argv[1])
