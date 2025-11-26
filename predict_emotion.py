import cv2
import numpy as np
import torch
from ultralytics import YOLO
from model_cnn import EmotionCNN  # model grayscale

#Config
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu") # chọn gpu nếu có còn không thì chay cpu
print("Using device:", DEVICE)

MODEL_PATH = "models/emotion_model.pth" #dùng file model.cảm xúc (đường dẫn đã được train rồi)
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

face_model = YOLO("models/yolov8n-face-lindevs.pt")  # đường dẫn model face (Load đường dẫn yolo face đã được huấn luyện)

#EmotionCNN(grayscale)
emotion_model = EmotionCNN(num_class=7).to(DEVICE) # tạo mô hình cnn rỗng (trọng số random) -> tạo một instance từ model cnn

# Load checkpoint, fix key fc3 nếu Sequential
state_dict = torch.load(MODEL_PATH, map_location=DEVICE)  #torch.load(...): Hàm này mở file đó ra, giải mã dữ liệu nhị phân và biến nó thành một từ điển (dictionary) chứa các tham số (ma trận số).
#map_location=DEVICE: Đây là tham số rất quan trọng.

#Nếu model được train trên máy chủ mạnh (có GPU xịn) nhưng bạn chạy code này trên laptop thường (chỉ có CPU), tham số này sẽ tự động chuyển đổi dữ liệu từ GPU về CPU để máy bạn đọc được mà không bị lỗi.
model_dict = emotion_model.state_dict() #Các ma trận số (Tensor) chứa trọng số của lớp đó.




# Trong model cũ: fc3 nằm trong Sequential, key tên "fc3.0.weight".

# Model mới: fc3 là nn.Linear, key "fc3.weight".

# Đoạn này chuyển key cũ → key mới để load đúng.
# Nếu checkpoint cũ có fc3.0.weight -> map về fc3.weight
fixed_dict = {}
for k, v in state_dict.items():
    if k.startswith("fc3.0."):
        new_k = k.replace("fc3.0.", "fc3.")
    else:
        new_k = k
    fixed_dict[new_k] = v

# Chỉ lấy các key khớp shape
pretrained_dict = {k: v for k, v in fixed_dict.items() if k in model_dict and v.size() == model_dict[k].size()}
model_dict.update(pretrained_dict)
emotion_model.load_state_dict(model_dict)
emotion_model.eval()
# Chỉ load những trọng số:

# Có tồn tại trong CNN hiện tại

# Và kích thước trùng khớp

# eval() để đưa CNN về chế độ dự đoán (không tính gradient).

# Sau bước này, CNN của bạn đã có “trí nhớ” và có thể dự đoán cảm xúc.

face_trackers = {}
#Nhận ảnh (BGR) -> detect face -> chuyển về grayscale -> predict cảm xúc
def predict_emotion(frame, padding=10): # nhận vào frame của anh
    #frame: Đây là bức ảnh (hoặc 1 khung hình từ video) mà bạn muốn xử lý.
    #padding=10: Đây là tham số "lề". Khi cắt khuôn mặt, ta muốn cắt rộng ra thêm 10 pixel mỗi bên để lấy trọn vẹn cằm, tóc (tránh cắt quá sát làm mất chi tiết khuôn mặt).

    results = face_model(frame, conf=0.5) #yolo nhận frame để phát hiện khuôn mặt
    # conf=0.5 ->  Ngưỡng tự tin. Chỉ chấp nhận những khuôn mặt mà AI chắc chắn trên 50%.
    r = results[0] #results[0]: YOLO được thiết kế để xử lý cùng lúc nhiều ảnh (batch). Vì ta chỉ gửi vào 1 ảnh, nên kết quả trả về là một danh sách (list). Ta lấy phần tử đầu tiên [0] tương ứng với bức ảnh đó.

    #Kiểm tra an toàn (Có mặt hay không?)
    # Nếu không phát hiện face
    if not r.boxes or len(r.boxes) == 0:
        return frame, []     # luôn trả 2 giá trị

    # Chỉ lấy face đầu tiên
    # box ở đây là những khuôn mặt được phát hiện trong cùng 1 ảnh 
    # box = r.boxes[0] #Nếu trong ảnh có 5 người, dòng này chỉ lấy người đầu tiên (người có độ tự tin cao nhất) để xử lý.
    # x1, y1, x2, y2 = map(int, box.xyxy[0].tolist()) #Lấy tọa độ theo định dạng: x1 (trái), y1 (trên), x2 (phải), y2 (dưới).
    # #Tọa độ do AI trả về thường là số thực (ví dụ: 105.43 pixel). Hàm này ép kiểu về số nguyên (int) để máy tính hiểu được vị trí pixel chính xác (vì không có pixel lẻ).
    # #lấy kích thước ảnh gốc
    # h, w, _ = frame.shape
    # #frame.shape: Trả về 3 thông số: Chiều cao (h), Chiều rộng (w), và Số kênh màu (thường là 3 - BGR).
    
    # x1, y1 = max(0, x1-padding), max(0, y1-padding) #x1 - padding: Lùi x1 sang trái 10 pixel để lấy rộng hơn. Tóm lại: Mở rộng vùng chọn, nhưng không được nhỏ hơn 0.
    # x2, y2 = min(w, x2+padding), min(h, y2+padding)  #Tóm lại: Mở rộng vùng chọn, nhưng không được lớn hơn kích thước thật của ảnh. Nếu lớn hơn sẽ bị crash

    # face = frame[y1:y2, x1:x2]
    # if face.size == 0:
    #     return "Neutral", frame, 1.0

    # #Chuyển sang grayscale 48x48
    # face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    # face = cv2.resize(face, (48, 48))
    # face = face.astype("float32") / 255.0
    # face = np.expand_dims(face, axis=0)  # CHW 1x48x48
    # face = np.expand_dims(face, axis=0)  # batch 1x1x48x48
    # face_tensor = torch.tensor(face, device=DEVICE) 

    #Predict
    # with torch.no_grad():
    #     outputs = emotion_model(face_tensor) #Cho qua model CNN EmotionCNN đã load trọng số từ emotion_model.pth
    #     probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]

    # idx = np.argmax(probs)
    # emotion = emotion_labels[idx]
    # confidence = float(probs[idx])

    # # --- Vẽ bounding box và nhãn ---
    # cv2.rectangle(frame, (x1,y1), (x2,y2), (255,0,0), 2)
    # cv2.putText(frame, f"{emotion} ({confidence*100:.1f}%)",
    #             (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    # return emotion, frame, confidence
    detected_emotions = [] # Danh sách lưu kết quả để ghi log nếu cần

    for box in r.boxes:
        # 1. Lấy tọa độ (Code cũ chỉ lấy boxes[0], giờ lấy 'box' hiện tại trong vòng lặp)
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        
        h, w, _ = frame.shape
        x1, y1 = max(0, x1-padding), max(0, y1-padding)
        x2, y2 = min(w, x2+padding), min(h, y2+padding)

        face = frame[y1:y2, x1:x2]
        
        # Nếu cắt ra mà mặt bị lỗi (size = 0) thì bỏ qua, chuyển sang mặt tiếp theo
        if face.size == 0:
            continue 

        # 2. Xử lý ảnh (Giữ nguyên logic cũ)
        try:
            face_gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
            face_resized = cv2.resize(face_gray, (48, 48))
            face_norm = face_resized.astype("float32") / 255.0
            face_input = np.expand_dims(face_norm, axis=0)  # 1x48x48
            face_input = np.expand_dims(face_input, axis=0) # 1x1x48x48
            face_tensor = torch.tensor(face_input, device=DEVICE)

            # 3. Predict
            with torch.no_grad():
                outputs = emotion_model(face_tensor)
                probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]

            idx = np.argmax(probs)
            emotion = emotion_labels[idx]
            confidence = float(probs[idx])

            # 4. Vẽ ngay lên frame (trong vòng lặp) # đaonj àny dùng để vẽ bouding box
            ## (A) VẼ KHUNG BAO (Bounding Box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            # (B) VIẾT CHỮ (Label)
            cv2.putText(frame, f"{emotion} ({confidence*100:.1f}%)",
                        (x1, y2 + 20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 
                        0.6,  # độ to nhỏ của chữ
                        (0, 255, 0), # màu của label
                        2
                    )
            # (B) VIẾT CHỮ (Label)
            # cv2.putText(frame, f"{emotion} ({confidence*100:.1f}%)",
            # (x1, y1 - 10),          # Vị trí đặt chữ (Hiện tại: Trên đầu hộp)
            # cv2.FONT_HERSHEY_SIMPLEX,
            # 0.8,                    # Kích thước chữ (Font Scale)
            # (0, 255, 0),            # Màu chữ (Xanh lá)
            # 2)                      # Độ dày nét chữ (Thickness)
            
            
            
            # Lưu kết quả vào danh sách
            detected_emotions.append((emotion, confidence))

        except Exception as e:
            print(f"Lỗi xử lý khuôn mặt: {e}")
            continue

    # Trả về frame đã được vẽ đầy đủ các mặt và danh sách kết quả
    return frame, detected_emotions
#Kiểm tra webcam
if __name__ == "__main__": #đọc từng frame, gọi emotion, frame, conf = predict_emotion(frame) rồi hiển thị.
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        emotion, frame, conf = predict_emotion(frame)
        cv2.imshow("Emotion Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
