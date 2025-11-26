import torch
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from torch.utils.data import DataLoader
from model_cnn import EmotionCNN
import argparse
import os
from tqdm import tqdm

def main():
    # --- 1. Cấu hình và lấy tham số dòng lệnh ---
    parser = argparse.ArgumentParser(description="Đánh giá độ chính xác của mô hình trên tập test.")
    parser.add_argument('--data_dir', type=str, default='data/train', help="Đường dẫn đến thư mục chứa dữ liệu test.")
    parser.add_argument('--model_path', type=str, default='models/emotion_model.pth', help="Đường dẫn đến file mô hình đã huấn luyện (.pth).")
    parser.add_argument('--batch_size', type=int, default=32, help="Kích thước batch cho việc đánh giá.")
    args = parser.parse_args()

    # Kiểm tra đường dẫn
    if not os.path.isdir(args.data_dir):
        print(f"Lỗi: Thư mục test không tồn tại tại '{args.data_dir}'")
        return
    if not os.path.exists(args.model_path):
        print(f"Lỗi: File mô hình không tồn tại tại '{args.model_path}'")
        return

    # --- 2. Thiết lập thiết bị ---
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Sử dụng thiết bị: {device}")

    # --- 3. Định nghĩa ---
    class_names = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']
    num_classes = len(class_names)

    # Transform (Lưu ý: Nếu bạn đang dùng model train 64x64 thì sửa số 48 thành 64 ở đây)
    test_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((48, 48)), 
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    # --- 4. Tải dữ liệu ---
    print(f"Đang tải dữ liệu test từ '{args.data_dir}'...")
    try:
        test_dataset = datasets.ImageFolder(root=args.data_dir, transform=test_transform)
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
        print(f"Tải xong. Tập test có {len(test_dataset)} ảnh.")
    except Exception as e:
        print(f"Lỗi load data: {e}")
        return

    # --- 5. Tải mô hình (CÓ FIX LỖI KEY fc3) ---
    print(f"Đang tải mô hình từ '{args.model_path}'...")
    model = EmotionCNN(num_class=num_classes).to(device)
    
    try:
        # Load file checkpoint
        state_dict = torch.load(args.model_path, map_location=device)
        model_dict = model.state_dict()

        # --- ĐOẠN FIX LỖI QUAN TRỌNG ---
        fixed_dict = {}
        for k, v in state_dict.items():
            # Nếu file cũ là fc3.0 (Sequential) thì đổi thành fc3 (Linear)
            if k.startswith("fc3.0."):
                new_k = k.replace("fc3.0.", "fc3.")
            else:
                new_k = k
            fixed_dict[new_k] = v

        # Lọc các key khớp
        pretrained_dict = {k: v for k, v in fixed_dict.items() 
                           if k in model_dict and v.size() == model_dict[k].size()}
        
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
        # -------------------------------
        
        model.eval()
        print("Tải mô hình thành công.")
    except Exception as e:
        print(f"Lỗi tải model: {e}")
        return

    # --- 6. Đánh giá ---
    class_correct = list(0. for i in range(num_classes))
    class_total = list(0. for i in range(num_classes))
    
    with torch.no_grad():
        print("Bắt đầu đánh giá...")
        # Đảm bảo indentation (thụt đầu dòng) đúng ở đây
        for images, labels in tqdm(test_loader, desc="Đang đánh giá"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            
            c = (predicted == labels).squeeze()
            
            # Xử lý trường hợp batch chỉ có 1 ảnh hoặc c không phải mảng
            if c.ndim == 0: 
                label = labels.item()
                class_correct[label] += c.item()
                class_total[label] += 1
            else:
                for i in range(labels.size(0)):
                    label = labels[i]
                    class_correct[label] += c[i].item()
                    class_total[label] += 1

    # --- 7. Kết quả ---
    print("\n" + "="*50)
    best_accuracy = -1.0
    best_class_name = "N/A"

    print("\n--- Độ chính xác theo từng lớp ---")
    for i in range(num_classes):
        if class_total[i] > 0:
            class_accuracy = 100 * class_correct[i] / class_total[i]
            print(f'{class_names[i]:<10}: {class_accuracy:.2f}% ({int(class_correct[i])}/{int(class_total[i])})')
            if class_accuracy > best_accuracy:
                best_accuracy = class_accuracy
                best_class_name = class_names[i]
        else:
            print(f'{class_names[i]:<10}: N/A')

    print("\n" + "="*50)
    print(f"=> Tốt nhất: '{best_class_name}' ({best_accuracy:.2f}%)")
    print("="*50)

if __name__ == '__main__':
    main()