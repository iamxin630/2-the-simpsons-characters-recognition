# 辛普森家庭角色辨識（The Simpsons Character Recognition）

> 以 ImageNet 預訓練 ResNet101 辨識《辛普森家庭》50 位角色，結合背景混合、MixUp/CutMix 與多種正則化策略，將驗證集 Top-1 準確率由 baseline 的 0.76 提升至 **0.91**。

## 亮點 / 成果

- **驗證集 Top-1 Accuracy 0.91、Loss 0.25**（50 類分類），較 baseline 的 0.76 提升 15 個百分點。
- **約 97,000 張影像、50 位角色**，每位角色約 1,800–2,000 張，類別分布均衡，訓練/驗證以 70%/30% 切分。
- **自訂 BackgroundMixing（p=0.35）**：將角色與隨機背景融合，降低模型對背景的偏差，是準確率提升的關鍵策略之一。
- **強/弱增強配比 70% : 30%**，涵蓋幾何變換、顏色調整、雜訊遮蔽與 MixUp/CutMix 樣本混合。
- **差異化學習率 + 漸進解凍**：先只訓練 `fc` 層，第 5 個 epoch 解凍 `layer4`；`fc` 學習率為其他層的 10 倍，兼顧新任務適應與保留 ImageNet 特徵。
- **模型可解釋性視覺化**：產出 50×50 混淆矩陣、最後卷積層 3x3 / 1x1 kernel 與 7x7 feature map，分析誤判集中於外觀相似角色。

## 技術棧

| 類別 | 技術 |
|------|------|
| 語言 / 框架 | Python 3.10、PyTorch 2.1.2、torchvision 0.16.2 |
| 模型 | ResNet101（ImageNet 預訓練） |
| 訓練策略 | AdamW、CrossEntropyLoss（Label Smoothing = 0.03）、ReduceLROnPlateau、EMA、差異化學習率、漸進解凍 |
| 資料增強 | RandomResizedCrop / Rotation / Perspective / ElasticTransform、ColorJitter / Grayscale / Invert / Solarize、BackgroundMixing、GaussianBlur / RandomErasing、MixUp、CutMix |
| 分析 / 視覺化 | scikit-learn（混淆矩陣）、matplotlib、opencv-python、Pillow、pandas、numpy |

## 系統架構 / 方法

### 資料集與前處理

- 資料集為《The Simpsons》50 名主要角色影像，總計約 **97,000 張圖片**，每位角色平均約 1,800–2,000 張，分布均衡。
- 訓練/驗證切分比例為 **70% / 30%**。

### 資料增強策略

| 類別 | 方法 | 說明 |
|------|------|------|
| 幾何變換 | RandomResizedCrop、Rotation、Perspective、ElasticTransform | 模擬多角度與比例差異 |
| 顏色調整 | ColorJitter、Grayscale、Invert、Solarize | 模擬不同光線與顏色環境 |
| 背景混合 | BackgroundMixing (p=0.35) | 將角色與隨機背景融合，降低背景偏差 |
| 雜訊與遮蔽 | GaussianBlur、RandomErasing | 模擬模糊與遮擋 |
| 資料混合 | MixUp、CutMix | 結合樣本特徵與標籤 |
| 使用比例 | 弱增強 30% ：強增強 70% | 提升對多樣場景與表情變化的魯棒性 |

### 模型架構與訓練設定

| 項目 | 設定 |
|------|------|
| 模型架構 | ResNet101（ImageNet 預訓練） |
| Optimizer | AdamW |
| Loss Function | CrossEntropyLoss（Label Smoothing = 0.03） |
| Batch Size | 16 |
| Initial Learning Rate | 0.0002 |
| Weight Decay | 0.0003 |
| Epochs | 25 |
| Learning Rate Strategy | ReduceLROnPlateau |
| 差異化學習率 | `fc` 層 ×1.0、其他層 ×0.1 |
| 凍結策略 | 先凍結全部卷積層、只訓練 `fc`；第 5 個 epoch 解凍 `layer4` |
| 穩定機制 | EMA（Exponential Moving Average） |

### 訓練流程

1. 初始化 ResNet101 並載入 ImageNet 權重。
2. 凍結所有卷積層，只訓練最後的全連接層（`fc`）。
3. 第 5 個 epoch 自動解凍 `layer4`，微調高階語義特徵。
4. 差異化學習率：`fc` 層學習率較高以適應新任務，其他層較低以保留通用特徵。
5. 以 MixUp 與 CutMix 提高樣本多樣性。
6. 每輪訓練後以驗證集監控準確率與 Loss，自動儲存最佳權重。

## 專案結構

```text
2-the-simpsons-characters-recognition/
├── 0.91_test.ipynb                    # 最終模型 notebook（驗證準確率 0.91）：訓練、評估與視覺化
├── submission.csv                     # 測試集預測結果
├── confusion_matrix.png               # 50×50 混淆矩陣
├── layer4_conv2_kernels_3x3.png       # 最後卷積層 3x3 kernel 視覺化
├── layer4_conv3_kernels_1x1.png       # 最後卷積層 1x1 kernel 視覺化
├── layer4_feature_map_7x7.png         # 最後一層 feature map
├── layer4_feature_map_7x7_v2.png      # 最後一層 feature map（另一範例）
└── README.md
```

## 如何執行

開啟 `0.91_test.ipynb` 並依序執行所有 cell 即可重現訓練、驗證與視覺化流程。資料集未包含在本 repo 中，需自行準備《The Simpsons》角色影像資料，並依實際存放位置調整 notebook 內的資料路徑。

開發環境版本：

| 套件 | 版本 |
|------|------|
| Python | 3.10 |
| torch | 2.1.2 |
| torchvision | 0.16.2 |
| numpy | 1.26.4 |
| pandas | 2.2.1 |
| scikit-learn | 1.5.1 |
| matplotlib | 3.8.4 |
| Pillow | 10.2.0 |
| tqdm | 4.66.2 |
| opencv-python | 4.9.0.80 |

## 實驗結果

### 驗證集表現

| 指標 | 數值 |
|------|------|
| Top-1 Accuracy | **0.91** |
| Loss | 0.25 |
| 混淆矩陣大小 | 50 × 50 |

模型在大部分角色的分類上表現穩定，少數誤判集中於外觀相似角色：

- `bart_simpson` ↔ `lisa_simpson`
- `homer_simpson` ↔ `abraham_grampa_simpson`
- `nelson_muntz` ↔ `barney_gumble`

### 混淆矩陣

模型預測結果的混淆矩陣如下圖（橫軸為真實類別、縱軸為預測類別）：

![Confusion Matrix](confusion_matrix.png)

### 效能比較與提升分析

| 模型版本 | Accuracy | 關鍵改進 |
|----------|----------|----------|
| baseline (final.ipynb) | 0.76 | 無 BackgroundMixing、MixUp |
| improved (0.91_test.ipynb) | **0.91** | 加入 BackgroundMixing、MixUp/CutMix、Label Smoothing、EMA、差異化學習率 |

提升原因分析：

1. **Background Mixing** 降低背景干擾，讓模型專注於角色本身特徵。
2. **差異化學習率** 讓高層快速學習新任務，同時保留低層的 ImageNet 通用特徵。
3. **Label Smoothing** 降低模型對單一類別的過度自信，改善泛化。
4. **強增強（70%）** 增加樣本多樣性，提升魯棒性。
5. **EMA** 提升訓練穩定性與最終效能。

### 卷積神經網路視覺化

成功視覺化最後卷積層的 3x3 與 1x1 卷積核，以及 feature map，觀察模型如何萃取特徵、對臉部不同區域的激活反應。

#### (a) 3x3 濾波器權重（卷積核）

![3x3 Conv Kernels](layer4_conv2_kernels_3x3.png)

ResNet 最後卷積層（conv2）的 3x3 濾波器，代表模型學習偵測局部特徵（如邊緣、顏色變化）的方式。

#### (b) 1x1 濾波器權重（卷積核）

![1x1 Conv Kernels](layer4_conv3_kernels_1x1.png)

最後卷積層的 1x1 濾波器，通常用於通道間的語義混合，在特徵萃取與通道聚合上扮演關鍵角色。

#### (c) 最後一層的特徵圖（Feature Map）

![Feature Map 1](layer4_feature_map_7x7.png)

最後卷積層後的 feature map，每張反映模型對影像特定區域（如臉部部位）的激活。

#### (d) 同層的另一張特徵圖

![Feature Map 2](layer4_feature_map_7x7_v2.png)

展示模型對不同區域的激活反應。

### 結論

- 模型能準確辨識《辛普森家庭》主要角色，並在不同背景、光線下維持穩定表現。
- 增強策略顯著提升模型的泛化能力；差異化學習率與 Label Smoothing 避免過擬合、使訓練更高效。
- 整體準確率由 **0.76**（baseline）提升至 **0.91**，顯示所採策略的顯著改善。

> 🎯 **驗證準確率：91%**　🚀 **Loss：0.25**　📈 **模型：ResNet101 + MixUp + CutMix + LabelSmoothing + BackgroundMixing**

### 未來展望

1. 加入 **Grad-CAM** 等可解釋性技術，視覺化模型關注區域。
2. 探索**半監督學習**以處理未知角色。
3. 延伸至**多角色同框場景檢測**或**動畫鏡頭分類**。
4. 進一步優化**背景混合**策略以減少語義錯配。
