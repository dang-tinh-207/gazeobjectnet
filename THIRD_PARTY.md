# Phần dùng lại của người khác

| Phần | Nguồn | Giấy phép | Dùng thế nào |
|---|---|---|---|
| EllSeg, weights `all` | https://github.com/RSKothari/EllSeg · [Kothari et al., TVCG 2021](https://doi.org/10.1109/tvcg.2021.3067765) | MIT | Weights giữ nguyên, đổi định dạng sang `weights/ellseg_all.npz`; bỏ nhánh hồi quy ellipse. Kiến trúc viết lại gọn trong `gonet/pupil.py` |
| UNISAL, weights fine-tune trên MIT1003 | https://github.com/rdroste/unisal · [Droste et al., ECCV 2020](https://doi.org/10.1007/978-3-030-58558-7_25) | Apache-2.0 | Weights giữ nguyên phần xử lý ảnh tĩnh (miền SALICON), đổi định dạng sang `weights/unisal_mit1003.npz`; bỏ phần video. Kiến trúc viết lại gọn trong `gonet/scene.py` |
| RITnet | https://github.com/AayushKrChaudhary/RITnet · [Chaudhary et al., ICCVW 2019](https://doi.org/10.1109/iccvw.2019.00568) | MIT | Kiến trúc viết lại trong `gonet/pupil.py`, để so với EllSeg. Không kèm weights |
| EVE GazeRefineNet | https://github.com/swook/EVE · [Park et al., ECCV 2020](https://doi.org/10.1007/978-3-030-58610-2_44) | MIT | Kiến trúc viết lại trong `gonet/refine.py`, chỉ làm baseline. Không kèm weights: tải `eve_refinenet_CGRU_oa_skip.pt` ở mục Releases |
| OSIE | https://github.com/NUS-VIP/predicting-human-gaze-beyond-pixels · [Xu et al., JoV 2014](https://doi.org/10.1167/14.1.28) | MIT | Dataset train và test. Không kèm, tự clone |
| Bản ghi mẫu Tobii Glasses 2 | https://github.com/dcnieho/GlassesViewer | MIT | Video không kèm, tự clone. `assets/` có hình ellipse đồng tử (EllSeg chạy ra) và đường viền tờ giấy (vẽ tay) |

Toàn văn giấy phép ở thư mục `licences/`. Ý tưởng lấy từ paper, code tự viết:
calibrate bằng hồi quy Bayes khép kín ([ALPaCA, Harrison et al., WAFR 2018](https://doi.org/10.1007/978-3-030-44051-0_19));
tự sửa độ lệch calibrate từ cảnh đang nhìn ([Sugano & Bulling, UIST 2015](https://doi.org/10.1145/2807442.2807445); [Müller et al., ETRA 2019](https://doi.org/10.1145/3314111.3319918); ở đây chỉ dùng mask, không dùng saliency);
hình đồng tử khi nhìn nghiêng ([Mathur et al., JoV 2013](https://doi.org/10.1167/13.6.3)).
Baseline cài lại theo mô tả trong paper: attention trên vật ([TransGaze-Object](https://arxiv.org/abs/2609.10139)),
xác suất theo khoảng cách tới mép mask ([Cao et al.](https://arxiv.org/abs/2611.25771)).
