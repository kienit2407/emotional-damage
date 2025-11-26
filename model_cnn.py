import torch
import torch.nn as nn
# Định nghĩa mô hình CNN
class EmotionCNN(nn.Module):
    def __init__(self, num_class=7): #số lớp cảm xúc. Nhận 7 class 
        super().__init__()

        # 4 BLOCK CNN (grayscale -> 1 channel)
        self.conv1 = self.make_block(1, 64)     # 1 kênh
        self.conv2 = self.make_block(64, 128)
        self.conv3 = self.make_block(128, 256)
        self.conv4 = self.make_block(256, 512)

        self.flatten_dim = 512 * 3 * 3   # = 4608 Đây là số nơ-ron sau 4 block CNN
        #48X48 qua 4 lần maxpool hình ảnh giảm 1 nửa
        
        # CÁC LỚP FULLY CONNECTED (FC)
        self.fc1 = nn.Sequential(
            nn.Linear(self.flatten_dim, 512), #Nén toàn bộ thông tin thành 512 neuron.
            nn.ReLU(), #tạo phi tuyến.
            nn.Dropout(0.3) #chống overfit.
        )
        self.fc2 = nn.Sequential(
            nn.Linear(512, 1024), #Tăng số nơ-ron lên 1024
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        self.fc3 = nn.Linear(1024, num_class) #(logits). tensor([ 1.2, -0.5, 0.3, 2.1, -1.0, 0.0, -0.7])

    def forward(self, x):
        x = self.conv1(x) #tìm cạnh, nét thẳng, đường viền
        
        x = self.conv2(x) #ghép cạnh thành hình thù (tròn, cong, chữ V...)
        x = self.conv3(x) #nhận biết mắt, mũi, miệng
        x = self.conv4(x)#trích xuất đặc trưng mức cao (pattern khuôn mặt tổng thể)

        x = x.view(x.size(0), -1) #trải phẳng bộ đặc trưng thành vector
        x = self.fc1(x) # học biểu diễn trừu tượng bậc cao
        x = self.fc2(x)# tiếp tục biến đổi không gian đặc trưng
        x = self.fc3(x)  # output 7 giá trị (mỗi giá trị cho 1 cảm xúc)

        return x
    #tạo ra 1 cụm nơ ron xử lý
    #nó là 1 bộ lọc trượt trên ảnh

# Mỗi bộ lọc học cách nhận biết đặc trưng:

# mép

# đường thẳng

# đường cong

# họa tiết
    def make_block(self, in_ch, out_ch): 
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(), #Đây là chức năng “bắn tín hiệu” của nơ-ron.
            
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(),
            nn.MaxPool2d(2) #MaxPool làm giảm kích thước ảnh đi 1 nửa.
            # Giúp mô hình “nhìn tổng thể hơn”
            # Giảm tính toán
            # Tập trung vào đặc trưng quan trọng nhất (giá trị max)
        )

# Kernel 3×3 là tiêu chuẩn tốt nhất cân bằng:
# tốc độ
# độ chính xác

# padding=1 để gì?
# Giúp ảnh giữ nguyên kích thước sau khi tích chập.
if __name__ == "__main__":
    model = EmotionCNN()
    dummy = torch.randn(1, 1, 48, 48)  # 1 channel
    out = model(dummy)
    print("Output:", out.shape)
