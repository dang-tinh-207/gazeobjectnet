# GazeObjectNet

Ảnh mắt + ảnh scene → **đang nhìn vật nào, xác suất bao nhiêu**. Đầu ra: một xác suất cho mỗi mask và một ô "không vật nào", tổng bằng 1.

```
frame mắt   ─ EllSeg* ─ mask đồng tử ─ ellipse ─ EyeHead ─ điểm nhìn + sai số ─┐
ảnh scene   ─ UNISAL* ─ bản đồ "chỗ người ta hay nhìn" ────────────────────────┼─ Fusion ─ P(đang nhìn vật j)
mask các món (VLM + SAM3, bao nhiêu món cũng được) ────────────────────────────┘
* weights công khai, giữ nguyên
```

## Chạy thử

```bash
pip install -r requirements.txt
python -m unittest discover -s tests                 # khoảng 15 giây
git clone https://github.com/dcnieho/GlassesViewer   # có một bản ghi Tobii Glasses 2 thật
python demo_tobii.py GlassesViewer --video demo.mp4  # khoảng 1 phút trên CPU
```

Trong video: vòng xanh lá là điểm nhìn do kính Tobii báo, chấm xanh dương là điểm nhìn của network.

## Các khối

| Khối | Vào → ra | Tham số | Weights |
|---|---|---|---|
| EllSeg | ảnh mắt → mask đồng tử | 2.181.179 | công khai, giữ nguyên |
| EyeHead | ellipse + 5 lần nhìn tag → điểm nhìn (độ) và sai số | 83.343 | train trên người đeo giả lập |
| UNISAL (`SceneNet`) | ảnh scene → log p(điểm nhìn) | 3.189.122 | công khai, giữ nguyên |
| Fusion | điểm nhìn + bản đồ + mask → xác suất từng vật | 9 | train trên OSIE |

- **Calibrate:** nhìn 5 tag một lần, giải một hệ tuyến tính, không train lại.
- **Món mới:** thêm một mask. Không có weight nào gắn với loại món.
- **Bộ nhớ:** sau mỗi lần dời mắt, Fusion cập nhật hai thứ: calibrate đang lệch bao nhiêu độ, và người này có hay nhìn vào các vật không.

## Checkpoint

Có sẵn trong `weights/`, clone về là chạy, không phải tải thêm.

| File | Cỡ | Khối | Ai train |
|---|---|---|---|
| `eyehead.npz` | 0,3 MB | EyeHead | mình train (`train_eye.py`), người đeo giả lập |
| `object.npz` | 2 KB | Fusion | mình train (`train_object.py`), dataset OSIE |
| `ellseg_all.npz` | 8 MB | EllSeg | tác giả EllSeg, giữ nguyên |
| `unisal_mit1003.npz` | 12 MB | UNISAL | tác giả UNISAL, giữ nguyên |

Nạp cả bốn: `GazeObjectNet.load('weights', ...)`.

## Dùng với kính của nhóm

```python
from gonet.model import GazeObjectNet
from gonet.sync import pair, estimate_lag

net = GazeObjectNet.load('weights', scene_size=(H, W), deg_per_px=57.3 / fx)   # fx: tiêu cự (px) sau khi undistort
net.calibrate(looks, tag_px)                  # looks[k]: vài frame mắt lúc nhìn tag k; tag_px[k]: tâm tag trong ảnh scene

for k, idx in enumerate(pair(eye_t, scene_t, lag)):            # 4 frame mắt cho 1 frame scene
    r = net.step(scene[k], [eye[i] for i in idx], masks[k])    # scene RGB, eye ảnh xám, masks: list HxW bool
    if r is not None:                                          # None = chớp mắt
        r['prob']                                              # [không vật nào, vật 1, vật 2, ...]

net.recentre(frames_nhin_tag, tag_px)         # mỗi lần nhìn AprilTag ở chân robot: bỏ phần lệch do kính trượt
```

- Hai camera phải dùng chung một đồng hồ, lưu thời điểm **chụp** từng frame. `estimate_lag` tìm độ trễ còn lại.
- Có bộ tìm đồng tử khác nhẹ hơn EllSeg thì đưa thẳng ellipse vào `step` thay cho frame mắt (`gonet.eyesim.from_cv`).
- Thu được data của nhóm thì dùng `refit.py` để fit lại 9 số của Fusion. Người đeo nhìn vào món được gọi tên, món đó là nhãn.

## Kết quả

Đúng vật (%). Point = lấy vật nằm dưới điểm nhìn.

**1. Ảnh có đồ ăn của OSIE** (188 ảnh không dùng để train, 5 người xem mới; ảnh, mask, đường nhìn là thật, sai số điểm nhìn là giả lập)

| Sai số điểm nhìn | 0,8° | 1,3° | 2,4° | 3,5° | 4,6° |
|---|---|---|---|---|---|
| Point | 81,8 | 74,1 | 58,0 | 46,0 | 37,3 |
| Saliency × mask | 84,7 | 79,0 | 69,7 | 61,9 | 55,1 |
| Attention kiểu TransGaze-Object, cài lại | 84,5 | 79,2 | 69,0 | 60,4 | 53,4 |
| Network, bỏ bộ nhớ | 84,3 | 79,9 | 71,1 | 63,2 | 56,6 |
| Network, bỏ UNISAL | 84,9 | 81,0 | 74,1 | 68,1 | 63,0 |
| **Network** | **85,4** | **81,6** | **75,9** | **71,7** | **68,3** |

Trên 60 ảnh trong số đó, ở 2,3°: network 78,8; EVE GazeRefineNet + mask 65,7 (weights gốc), 68,5 (train tiếp 400 bước trên CPU).

**2. Cả chuỗi, camera mắt giả lập, kính trượt sau khi calibrate**

| Kính trượt | 0 mm | 0,25 mm | 0,5 mm | 1 mm |
|---|---|---|---|---|
| Affine + point | 78,7 | 58,2 | 40,3 | 24,9 |
| EyeHead + saliency × mask | 84,7 | 68,7 | 48,3 | 27,8 |
| Network | 84,8 | 70,7 | 53,0 | 35,0 |
| Affine + point, sau khi nhìn tag | 76,5 | 76,5 | 76,4 | 75,7 |
| EyeHead + saliency × mask, sau khi nhìn tag | 84,1 | 83,7 | 82,6 | 79,4 |
| **Network, sau khi nhìn tag** | **84,3** | **83,9** | **83,3** | **80,7** |

Sai số điểm nhìn dưới khoảng 1° thì network chỉ ngang saliency × mask. Phần hơn nằm ở lúc sai số từ khoảng 2° trở lên.

**3. Bản ghi thật** (Tobii Glasses 2, 1 người, 28 giây, tìm ghim đỏ trên hai bảng dán kín 23 tờ giấy; chấm bằng điểm nhìn của Tobii; 10 giây đầu để calibrate, 18 giây sau để chấm, trung bình 12 cách chọn 5 điểm calibrate)

| | Sai số điểm nhìn | Mọi frame | Lúc nhìn vào một tờ giấy | Lúc nhìn khe giữa các tờ |
|---|---|---|---|---|
| Affine + point | 1,50° | 72,1 | 78,9 | **58,2** |
| EyeHead + Gaussian × mask | 1,60° | **72,4** | 81,1 | 54,4 |
| EyeHead + saliency × mask | 1,60° | 65,7 | 82,9 | 30,2 |
| Network | 1,60° | 69,0 | **83,6** | 38,8 |

- Ở đây network hơn saliency × mask nhưng thua hai cách không dùng saliency: đúng hơn khi nhìn vào giấy, sai nhiều hơn ở khe hẹp giữa các tờ. Fit lại 9 số bằng 10 giây đầu không làm số này tăng (68,9).
- `demo_tobii.py` chỉ chạy một cách chọn 5 điểm, chấm trên cả bản ghi: network 72,2, affine + point 73,9.
- Dời đồng tử 4 px như khi kính trượt: sai số 4,0°. Nhìn một điểm đã biết: còn 1,5°.
- Dùng thẳng mạng gaze có sẵn thì không được: sau khi calibrate 5 điểm, lúc mắt đứng yên, EVE EyeNet lệch 7,4°, model mắt của Aria lệch 8,8°, affine 1,2°, EyeHead 1,0°.
- Bản ghi này đã dùng để tìm lỗi và để đo độ nhiễu cho người đeo giả lập, nên không còn là test sạch.

## Giới hạn

- Chưa có frame nào từ kính của nhóm. EyeHead train hoàn toàn trên người đeo giả lập.
- OSIE là ngắm ảnh tự do trên màn hình, không phải ngồi ăn trước bàn.
- Khe hẹp hơn sai số điểm nhìn thì network nghiêng về phía vật.
- EllSeg nặng (12,7 GMAC mỗi frame, khoảng 0,3 giây trên 2 luồng CPU), cần GPU để chạy real-time. Chưa đo trên GPU.
- Đầu ra là vật **đang nhìn**, chưa phải món **muốn ăn**.

## Đã thử và bỏ

- Đoán kính trượt từ hình dạng đồng tử: tốt trong giả lập, trên bản ghi thật báo trượt sai tới 7°.
- Học độ lệch từ saliency: người đang có việc phải làm không nhìn theo saliency, độ lệch bị kéo sai cùng một hướng. Giờ chỉ học từ mask. [Müller et al., ETRA 2019](https://doi.org/10.1145/3314111.3319918) cũng nêu điểm yếu này của saliency.
- Thêm một mạng nhỏ sau Fusion: không hơn.

## Train lại

```bash
git clone https://github.com/NUS-VIP/predicting-human-gaze-beyond-pixels
python prepare.py predicting-human-gaze-beyond-pixels
python train_eye.py          # EyeHead
python train_object.py       # 9 số của Fusion
python evaluate_chain.py     # bảng 2
```

Chạy được trên CPU. Nguồn và giấy phép của phần dùng lại: `THIRD_PARTY.md`.
