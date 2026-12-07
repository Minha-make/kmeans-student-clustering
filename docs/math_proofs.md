# Cơ sở toán học của thuật toán K-means và khởi tạo K-means++

Tài liệu này trình bày đầy đủ cơ sở toán học cho Chương 2 của đồ án *"Ứng dụng thuật toán K-means trong phân cụm dữ liệu sinh viên dựa trên kết quả học tập"*, bao gồm: (1) phát biểu hình thức bài toán phân hoạch, (2) chứng minh hàm mục tiêu $J$ không tăng và hội tụ sau hữu hạn bước về cực tiểu địa phương kèm phản ví dụ cực tiểu địa phương vs toàn cục, (3) phân tích phân phối chọn tâm $D(x)^2$ của K-means++, và (4) đối chiếu trực tiếp với chuỗi giá trị `inertia_history_` chạy thật từ `src/kmeans.py`.

---

## 1. Phát biểu hình thức bài toán phân cụm K-means

### 1.1. Không gian dữ liệu và tập phân hoạch
Cho tập dữ liệu gồm $n$ quan sát trong không gian Euclid $d$ chiều:
$$X = \{x_1, x_2, \dots, x_n\} \subset \mathbb{R}^d, \qquad x_i = (x_{i1}, x_{i2}, \dots, x_{id})^\top \in \mathbb{R}^d.$$
Trong bài toán của đồ án (dữ liệu UCI #697 sau bước lọc `enrolled > 0` ở cả hai học kỳ và chốt cổng `D003`, `D004`, `D_FEAT`), ta có $n = 4.244$ sinh viên và $d = 7$ đặc trưng học tập chuẩn hóa (`approve_1st`, `approve_2nd`, `noeval_1st`, `noeval_2nd`, `grade_1st`, `grade_2nd`, `grade_delta`).

Với số cụm cho trước $K \in \{1, 2, \dots, n\}$, một **phân hoạch cứng** (hard partition) $\mathcal{P} = \{C_1, C_2, \dots, C_K\}$ của tập chỉ số $\{1, \dots, n\}$ thỏa mãn:
$$C_k \subseteq \{1, \dots, n\}, \qquad C_k \cap C_\ell = \emptyset \;\; (\forall k \ne \ell), \qquad \bigcup_{k=1}^{K} C_k = \{1, \dots, n\}.$$
Gọi $M = \{\mu_1, \mu_2, \dots, \mu_K\} \subset \mathbb{R}^d$ là tập $K$ **tâm cụm** (centroids) tương ứng.

### 1.2. Hàm mục tiêu tổng bình phương khoảng cách trong cụm (WCSS / Inertia)
Bài toán phân cụm K-means (MacQueen, 1967; Lloyd, 1982) tìm phân hoạch $\mathcal{P}$ và bộ tâm cụm $M$ sao cho cực tiểu hóa hàm mục tiêu:
$$\min_{\mathcal{P},\, M} \; J(\mathcal{P}, M) = \sum_{k=1}^{K} \sum_{i \in C_k} \|x_i - \mu_k\|_2^2,$$
trong đó $\|u - v\|_2^2 = \sum_{j=1}^{d} (u_j - v_j)^2$ là bình phương khoảng cách Euclid trong $\mathbb{R}^d$.

Tương đương, nếu dùng ma trận biến chỉ báo nhị phân $R = (r_{ik}) \in \{0, 1\}^{n \times K}$ với $r_{ik} = 1 \iff i \in C_k$ và $\sum_{k=1}^{K} r_{ik} = 1$ ($\forall i = 1, \dots, n$), hàm mục tiêu có dạng:
$$\min_{R,\, M} \; J(R, M) = \sum_{i=1}^{n} \sum_{k=1}^{K} r_{ik} \|x_i - \mu_k\|_2^2.$$

### 1.3. Bản chất tối ưu và hệ quả hình học đối với tiền xử lý
- **Tính phi lồi và tổ hợp**: Dù với $R$ cố định, $J(R, M)$ là hàm bậc hai lồi theo $M$, và với $M$ cố định, bài toán theo $R$ giải được tức thời theo từng điểm $i$, nhưng bài toán tối ưu đồng thời theo cả $(R, M)$ là bài toán tối ưu tổ hợp phi lồi (NP-hard trong trường hợp tổng quát theo $n, d, K$). Do đó trong thực tế ta giải xấp xỉ bằng phương pháp tối ưu luân phiên (block coordinate descent) của Lloyd (1982).
- **Ý nghĩa hình học của chuẩn hóa và lựa chọn đặc trưng**:
  - Vì $\|x_i - \mu_k\|_2^2 = \sum_{j=1}^{d} (x_{ij} - \mu_{kj})^2$, mọi đặc trưng có biên độ số lớn hơn (ví dụ `grade_1st` $\in [0, 20]$ so với `approve_1st` $\in [0, 1]$) sẽ chi phối bình phương khoảng cách nếu không chuẩn hóa (`ZScoreScaler` hoặc `MinMaxScaler`).
  - Khoảng cách Euclid giả định mỗi trục tọa độ là đại lượng liên tục có hiệu số mang ý nghĩa hình học; do đó các biến phân loại mã hóa số nguyên (`Course`, `Application mode`...) không được đưa vào $X$ (`D002`).
  - Các đặc trưng tương quan tuyến tính mạnh (5 cặp $|r| > 0{,}8$ trong EDA) và các điểm ngoại lai (như `noeval_2nd = 2.0`) làm tăng trọng số theo hướng tương ứng trong khoảng cách Euclid; đây là cơ sở để kiểm chứng độ nhạy giữa `z-score` và `min-max` ở `T10` và phân tích hạn chế ở `T12`.

---

## 2. Thuật toán Lloyd và chứng minh hội tụ

### 2.1. Thuật toán lặp luân phiên (Lloyd, 1982)
Xuất phát từ tập tâm khởi tạo $M^{(0)} = \{\mu_1^{(0)}, \dots, \mu_K^{(0)}\}$, tại mỗi vòng lặp $t = 1, 2, \dots$:
1. **Bước gán cụm (Assignment step)**: Giữ cố định $M^{(t-1)}$, gán mỗi điểm $x_i$ vào cụm có tâm gần nhất:
   $$c_i^{(t)} = \arg\min_{k \in \{1, \dots, K\}} \|x_i - \mu_k^{(t-1)}\|_2^2, \qquad C_k^{(t)} = \{i \in \{1, \dots, n\} : c_i^{(t)} = k\}.$$
   *(Quy ước phá hòa nhất quán: nếu có nhiều tâm cùng đạt khoảng cách nhỏ nhất, chọn chỉ số $k$ nhỏ nhất — khớp trực tiếp với `np.argmin` trong `src/kmeans.py`.)*
2. **Bước cập nhật tâm (Update step)**: Giữ cố định $\mathcal{P}^{(t)}$, cập nhật tâm mới cho từng cụm không rỗng:
   $$\mu_k^{(t)} = \frac{1}{|C_k^{(t)}|} \sum_{i \in C_k^{(t)}} x_i \qquad (\forall k \text{ với } |C_k^{(t)}| > 0).$$
3. **Điều kiện dừng**: Dừng khi phân hoạch không đổi ($\mathcal{P}^{(t)} = \mathcal{P}^{(t-1)}$), hoặc độ giảm $J^{(t-1)} - J^{(t)} \le \text{tol}$, hoặc đạt `max_iter`.

Ký hiệu giá trị hàm mục tiêu sau hai bước con của vòng lặp $t$:
$$J^{(t-1)} = J(\mathcal{P}^{(t-1)}, M^{(t-1)}), \qquad J^{(t,\text{assign})} = J(\mathcal{P}^{(t)}, M^{(t-1)}), \qquad J^{(t,\text{update})} = J(\mathcal{P}^{(t)}, M^{(t)}).$$
*(Tại vòng lặp đầu tiên $t = 1$, $J^{(1,\text{assign})} = J(\mathcal{P}^{(1)}, M^{(0)})$ là mốc khởi đầu của dãy.)*

### 2.2. Bổ đề 1: Tính tối ưu duy nhất của trung bình mẫu
> **Bổ đề 1.** Cho một tập con khác rỗng $C \subseteq \{1, \dots, n\}$ và hàm $f(\mu) = \sum_{i \in C} \|x_i - \mu\|_2^2$ xác định trên $\mathbb{R}^d$. Khi đó $f(\mu)$ đạt cực tiểu toàn cục duy nhất tại trung bình mẫu $\bar{x}_C = \frac{1}{|C|} \sum_{i \in C} x_i$.

**Chứng minh (Cách 1 — Đại số, không cần đạo hàm):**
Với mọi $\mu \in \mathbb{R}^d$, viết $x_i - \mu = (x_i - \bar{x}_C) + (\bar{x}_C - \mu)$ và khai triển chuẩn Euclid bình phương:
$$\begin{aligned}
f(\mu) &= \sum_{i \in C} \|(x_i - \bar{x}_C) + (\bar{x}_C - \mu)\|_2^2 \\
&= \sum_{i \in C} \|x_i - \bar{x}_C\|_2^2 + 2\left(\sum_{i \in C} (x_i - \bar{x}_C)\right)^\top (\bar{x}_C - \mu) + \sum_{i \in C} \|\bar{x}_C - \mu\|_2^2.
\end{aligned}$$
Theo định nghĩa trung bình mẫu $\bar{x}_C = \frac{1}{|C|} \sum_{i \in C} x_i$, ta có $\sum_{i \in C} (x_i - \bar{x}_C) = \sum_{i \in C} x_i - |C|\bar{x}_C = \mathbf{0}$, nên hạng tử chéo triệt tiêu hoàn toàn:
$$f(\mu) = \sum_{i \in C} \|x_i - \bar{x}_C\|_2^2 + |C|\,\|\bar{x}_C - \mu\|_2^2 = f(\bar{x}_C) + |C|\,\|\bar{x}_C - \mu\|_2^2.$$
Vì $|C| > 0$ và $\|\bar{x}_C - \mu\|_2^2 \ge 0$ với dấu bằng xảy ra khi và chỉ khi $\mu = \bar{x}_C$, suy ra $f(\mu) \ge f(\bar{x}_C)$ với mọi $\mu \in \mathbb{R}^d$, và $\bar{x}_C$ là điểm cực tiểu duy nhất. $\blacksquare$

**Chứng minh (Cách 2 — Giải tích, kiểm tra bổ trợ):**
Tính gradient và ma trận Hessian của $f$ theo $\mu$:
$$\nabla_\mu f(\mu) = -2 \sum_{i \in C} (x_i - \mu) = 2|C|\mu - 2\sum_{i \in C} x_i, \qquad \nabla^2_\mu f(\mu) = 2|C|\, I_d \succ 0.$$
Do Hessian xác định dương chặt trên toàn $\mathbb{R}^d$, $f$ là hàm lồi chặt, nên điểm dừng duy nhất $\nabla_\mu f(\mu) = \mathbf{0} \iff \mu = \bar{x}_C$ chính là cực tiểu toàn cục duy nhất. $\blacksquare$

### 2.3. Định lý 1: Tính không tăng đơn điệu của hàm mục tiêu $J$
> **Định lý 1.** Ở mọi vòng lặp $t \ge 1$ của thuật toán Lloyd, hàm mục tiêu $J$ không bao giờ tăng qua cả hai bước con:
> $$J^{(t,\text{update})} \le J^{(t,\text{assign})} \le J^{(t-1)}.$$

**Chứng minh:**
1. **Chứng minh $J^{(t,\text{assign})} \le J^{(t-1)}$** (với mọi $t \ge 2$):
   Theo quy tắc bước gán cụm, với từng quan sát $i \in \{1, \dots, n\}$, chỉ số cụm mới $c_i^{(t)}$ được chọn để cực tiểu hóa khoảng cách tới bộ tâm $M^{(t-1)}$, tức là:
   $$\|x_i - \mu_{c_i^{(t)}}^{(t-1)}\|_2^2 = \min_{k \in \{1, \dots, K\}} \|x_i - \mu_k^{(t-1)}\|_2^2 \le \|x_i - \mu_{c_i^{(t-1)}}^{(t-1)}\|_2^2.$$
   Cộng vế theo vế trên toàn bộ $i = 1, \dots, n$:
   $$J^{(t,\text{assign})} = \sum_{i=1}^{n} \|x_i - \mu_{c_i^{(t)}}^{(t-1)}\|_2^2 \le \sum_{i=1}^{n} \|x_i - \mu_{c_i^{(t-1)}}^{(t-1)}\|_2^2 = J^{(t-1)}.$$
2. **Chứng minh $J^{(t,\text{update})} \le J^{(t,\text{assign})}$**:
   Áp dụng trực tiếp **Bổ đề 1** cho từng cụm không rỗng $C_k^{(t)}$ (với $\mu = \mu_k^{(t-1)}$ và $\bar{x}_{C_k^{(t)}} = \mu_k^{(t)}$):
   $$\sum_{i \in C_k^{(t)}} \|x_i - \mu_k^{(t)}\|_2^2 \le \sum_{i \in C_k^{(t)}} \|x_i - \mu_k^{(t-1)}\|_2^2 \qquad (\forall k \text{ với } |C_k^{(t)}| > 0).$$
   Cộng vế theo vế trên mọi cụm $k = 1, \dots, K$, ta thu được:
   $$J^{(t,\text{update})} = \sum_{k=1}^{K} \sum_{i \in C_k^{(t)}} \|x_i - \mu_k^{(t)}\|_2^2 \le \sum_{k=1}^{K} \sum_{i \in C_k^{(t)}} \|x_i - \mu_k^{(t-1)}\|_2^2 = J^{(t,\text{assign})}.$$

3. **Bảo toàn tính không tăng khi xuất hiện cụm rỗng** (khớp cài đặt `_update_centers` trong `src/kmeans.py`):
   Giả sử sau bước gán cụm có một cụm $k_0$ rỗng ($C_{k_0}^{(t)} = \emptyset$). Ta chọn điểm $i^* = \arg\max_i \|x_i - \mu_{c_i^{(t)}}^{(t-1)}\|_2^2$ (đang thuộc một cụm $k_1$ nào đó), tách $i^*$ khỏi $C_{k_1}^{(t)}$ để lập cụm đơn lẻ $\tilde{C}_{k_0}^{(t)} = \{i^*\}$ và đặt tâm mới $\mu_{k_0}^{(t)} = x_{i^*}$. Khi đó:
   - Đóng góp của điểm $i^*$ vào $J$ giảm từ $\|x_{i^*} - \mu_{k_1}^{(t-1)}\|_2^2 \ge 0$ xuống $\|x_{i^*} - x_{i^*}\|_2^2 = 0$.
   - Với phần còn lại của cụm $k_1$ là $\tilde{C}_{k_1}^{(t)} = C_{k_1}^{(t)} \setminus \{i^*\}$, cập nhật tâm mới bằng trung bình của $\tilde{C}_{k_1}^{(t)}$ tiếp tục thỏa Bổ đề 1:
     $$\sum_{i \in \tilde{C}_{k_1}^{(t)}} \|x_i - \mu_{k_1}^{(t)}\|_2^2 \le \sum_{i \in \tilde{C}_{k_1}^{(t)}} \|x_i - \mu_{k_1}^{(t-1)}\|_2^2 \le \sum_{i \in C_{k_1}^{(t)}} \|x_i - \mu_{k_1}^{(t-1)}\|_2^2.$$
   Do đó ngay cả khi xảy ra cụm rỗng, bất đẳng thức $J^{(t,\text{update})} \le J^{(t,\text{assign})}$ vẫn được bảo toàn tuyệt đối. $\blacksquare$

### 2.4. Định lý 2: Hội tụ sau hữu hạn bước về cực tiểu địa phương
> **Định lý 2.** Với quy ước phá hòa nhất quán (chọn chỉ số cụm nhỏ nhất khi có khoảng cách bằng nhau) và điều kiện dừng khi phân hoạch không đổi, thuật toán Lloyd luôn dừng sau hữu hạn bước và hội tụ về một điểm cố định (cực tiểu địa phương theo tọa độ khối).

**Chứng minh:**
1. Mỗi điểm $x_i$ ($i = 1, \dots, n$) chỉ có thể được gán vào một trong $K$ cụm, nên tổng số phân hoạch có thể của $n$ điểm vào $K$ cụm là hữu hạn và bị chặn trên chặt bởi:
   $$|\{\text{mọi phân hoạch của } n \text{ điểm vào } K \text{ cụm}\}| \le K^n.$$
   *(Nếu chỉ xét các phân hoạch không rỗng không phân biệt thứ tự nhãn cụm, số lượng chính xác là số Stirling loại hai $S(n, K) \le K^n / K!$.)*
2. Vì mỗi phân hoạch $\mathcal{P}$ xác định duy nhất bộ tâm cụm tối ưu $M(\mathcal{P})$ (theo Bổ đề 1), nên giá trị hàm mục tiêu $J(\mathcal{P}, M(\mathcal{P}))$ hoàn toàn được xác định bởi $\mathcal{P}$.
3. Xét dãy giá trị $J^{(1)} \ge J^{(2)} \ge \dots \ge 0$ (theo Định lý 1). Giả sử tại bước $t$, phân hoạch $\mathcal{P}^{(t)}$ khác $\mathcal{P}^{(t-1)}$:
   - Nếu $J^{(t)} < J^{(t-1)}$, phân hoạch $\mathcal{P}^{(t-1)}$ (cũng như mọi phân hoạch trước đó có $J \ge J^{(t-1)}$) không bao giờ có thể quay lại vì dãy $J$ không tăng.
   - Nếu xảy ra trường hợp biên $J^{(t,\text{assign})} = J^{(t-1)}$ (chỉ xảy ra khi có điểm nằm đúng trên trung trực giữa hai tâm cụm), quy ước phá hòa nhất quán (`np.argmin` chọn chỉ số nhỏ nhất) bảo đảm gán cùng một nhãn nếu tâm cụm không đổi; hơn nữa khi `tol > 0`, điều kiện $J^{(t-1)} - J^{(t)} \le \text{tol}$ sẽ ngắt vòng lặp ngay mà không chu trình hóa.
4. Do số phân hoạch khả dĩ hữu hạn ($\le K^n$) và mỗi bước giảm chặt $J$ loại bỏ ít nhất một phân hoạch khỏi khả năng lặp lại, thuật toán **chắc chắn kết thúc sau hữu hạn bước** (không vượt quá $K^n$ vòng lặp).
5. Tại thời điểm dừng $(\mathcal{P}^*, M^*)$, không thể giảm thêm $J$ bằng cách giữ nguyên $M^*$ và đổi $\mathcal{P}$, cũng không thể giảm thêm $J$ bằng cách giữ nguyên $\mathcal{P}^*$ và đổi $M$. Đây là một **điểm cố định / cực tiểu địa phương từng phần** của $J$, nhưng **không bảo đảm là cực tiểu toàn cục**. $\blacksquare$

### 2.5. Phản ví dụ minh họa cực tiểu địa phương vs cực tiểu toàn cục (Hình chữ nhật $4 \times 2$)
Xét 4 điểm trong $\mathbb{R}^2$ tạo thành hình chữ nhật kích thước $4 \times 2$ với $K = 2$:
$$x_1 = (0, 0), \qquad x_2 = (0, 2), \qquad x_3 = (4, 0), \qquad x_4 = (4, 2).$$

- **Cấu hình A — Cực tiểu toàn cục (chia dọc theo hai cạnh ngắn)**:
  - Khởi tạo $M^{(0)} = \{(0, 0), (4, 0)\}$ (hoặc hai đỉnh chéo $\{(0, 0), (4, 2)\}$).
  - Gán cụm: $C_1 = \{x_1, x_2\}$, $C_2 = \{x_3, x_4\}$; cập nhật tâm: $\mu_1 = (0, 1)$, $\mu_2 = (4, 1)$.
  - Kiểm tra vòng tiếp theo: mọi điểm giữ nguyên nhãn, thuật toán dừng với giá trị tối ưu toàn cục:
    $$J^* = \|(0,0)-(0,1)\|^2 + \|(0,2)-(0,1)\|^2 + \|(4,0)-(4,1)\|^2 + \|(4,2)-(4,1)\|^2 = 1 + 1 + 1 + 1 = 4.$$
- **Cấu hình B — Cực tiểu địa phương kém (chia ngang theo hai cạnh dài)**:
  - Khởi tạo $M^{(0)} = \{(0, 0), (0, 2)\}$.
  - Bước gán cụm đầu tiên: $x_1 = (0,0)$ và $x_3 = (4,0)$ đều gần $(0,0)$ hơn $(0,2)$ (vì $16 < 20$); tương tự $x_2, x_4$ gần $(0,2)$ hơn $(0,0)$. Suy ra $C_1 = \{x_1, x_3\}$, $C_2 = \{x_2, x_4\}$.
  - Bước cập nhật tâm: $\mu_1 = (2, 0)$, $\mu_2 = (2, 2)$.
  - Bước gán cụm tiếp theo: khoảng cách từ $x_1=(0,0)$ tới $\mu_1=(2,0)$ là $2$, tới $\mu_2=(2,2)$ là $\sqrt{8} > 2$ (tương tự cho cả 3 điểm còn lại). Không điểm nào đổi cụm — thuật toán **hội tụ và kẹt vĩnh viễn** tại:
    $$J_{\text{local}} = 4 + 4 + 4 + 4 = 16 = 4\, J^*.$$

**Kiểm chứng trực tiếp bằng `KMeansScratch` (`tol = 1e-12`, `n_init = 1`):**
- `init = [[0, 0], [4, 0]]` $\rightarrow$ `labels = [0, 0, 1, 1]`, `centers = [[0, 1], [4, 1]]`, `J = 4.0`, `n_iter = 1`.
- `init = [[0, 0], [4, 2]]` $\rightarrow$ `labels = [0, 0, 1, 1]`, `centers = [[0, 1], [4, 1]]`, `J = 4.0`, `n_iter = 1`.
- `init = [[0, 0], [0, 2]]` $\rightarrow$ `labels = [0, 1, 0, 1]`, `centers = [[2, 0], [2, 2]]`, `J = 16.0`, `n_iter = 1`.

Ví dụ nhỏ này cho thấy rõ: bản thân thuật toán Lloyd đảm bảo $J$ không tăng và dừng hữu hạn, nhưng **chất lượng nghiệm phụ thuộc mạnh vào điểm khởi tạo**, thậm chí có thể xấu gấp nhiều lần $J^*$.

---

## 3. Phân tích cơ chế khởi tạo K-means++ (Arthur & Vassilvitskii, 2007)

### 3.1. Thuật toán chọn tâm theo phân phối $D(x)^2$
Để khắc phục nhược điểm khởi tạo ngẫu nhiên đồng đều (dễ đặt nhiều tâm vào cùng một cụm lớn và bỏ sót các cụm khác), Arthur & Vassilvitskii (2007) đề xuất thuật toán **K-means++**:
1. Chọn tâm đầu tiên $\mu_1^{(0)}$ ngẫu nhiên đồng đều từ tập dữ liệu $X$.
2. Với mỗi tâm tiếp theo $k = 2, \dots, K$, gọi $\mathcal{C}_{k-1} = \{\mu_1^{(0)}, \dots, \mu_{k-1}^{(0)}\}$ là tập các tâm đã chọn. Tính bình phương khoảng cách ngắn nhất từ mỗi điểm $x_i \in X$ tới tập tâm hiện có:
   $$D(x_i)^2 = \min_{c \in \mathcal{C}_{k-1}} \|x_i - c\|_2^2.$$
3. Chọn điểm dữ liệu $x_i$ làm tâm tiếp theo $\mu_k^{(0)}$ theo phân phối xác suất rời rạc:
   $$P(\mu_k^{(0)} = x_i) = \frac{D(x_i)^2}{\sum_{j=1}^{n} D(x_j)^2}.$$
4. Lặp lại bước 2–3 cho đến khi đủ $K$ tâm, sau đó chạy thuật toán Lloyd tiêu chuẩn.

### 3.2. Ý nghĩa hình học của trọng số $D(x)^2$
- **Đồng nhất với hàm mục tiêu $J$**: Với bộ tâm hiện tại $\mathcal{C}_{k-1}$, tổng bình phương sai số toàn tập chính là $\Phi(\mathcal{C}_{k-1}) = \sum_{j=1}^n D(x_j)^2$. Do đó xác suất chọn một điểm thuộc một cụm thật $C^*$ chưa có tâm bằng chính **tỷ trọng đóng góp của cụm $C^*$ vào sai số toàn cục hiện tại**:
  $$P(\mu_k^{(0)} \in C^*) = \frac{\sum_{x \in C^*} D(x)^2}{\sum_{j=1}^{n} D(x_j)^2}.$$
  Cụm nào đang nằm xa các tâm đã chọn và gây ra sai số bình phương lớn nhất sẽ có xác suất cao nhất được chọn làm tâm tiếp theo.
- **Kháng nhiễu chọn trùng cụm**: Các điểm đã gần tâm sẵn có có $D(x)^2 \approx 0$ nên xác suất bị chọn lặp lại rất nhỏ; ngược lại, các cụm ở xa được "phủ" nhanh chóng ngay từ pha khởi tạo.
- **Minh họa định lượng trên chính hình chữ nhật $4 \times 2$ ở Mục 2.5**:
  Giả sử tâm đầu tiên chọn trúng $x_1 = (0, 0)$. Khi đó bình phương khoảng cách tới $\mathcal{C}_1 = \{x_1\}$ là:
  $$D(x_1)^2 = 0, \qquad D(x_2)^2 = 4, \qquad D(x_3)^2 = 16, \qquad D(x_4)^2 = 20, \qquad \sum_{j=1}^4 D(x_j)^2 = 40.$$
  Phân phối chọn tâm thứ hai của K-means++ là:
  $$P(x_2) = \frac{4}{40} = 10\%, \qquad P(x_3) = \frac{16}{40} = 40\%, \qquad P(x_4) = \frac{20}{40} = 50\%.$$
  Như vậy, xác suất rơi vào cực tiểu địa phương xấu ($x_2$, $J=16$) giảm từ $1/3 \approx 33{,}3\%$ (khởi tạo ngẫu nhiên đồng đều không hoàn lại) xuống còn **$10\%$**, còn xác suất đạt cực tiểu toàn cục ($x_3$ hoặc $x_4$, $J^* = 4$) tăng từ $66{,}7\%$ lên **$90\%$** ngay từ 1 lần khởi tạo.

### 3.3. Định lý chặn kỳ vọng $O(\log K)$ và hệ quả thực hành
> **Định lý 3 (Arthur & Vassilvitskii, 2007).** Với mọi tập dữ liệu $X \subset \mathbb{R}^d$ và mọi số cụm $K \ge 1$, nếu chọn bộ tâm khởi tạo $M^{(0)}$ theo thuật toán K-means++, thì kỳ vọng của hàm mục tiêu ngay sau khởi tạo thỏa mãn:
> $$\mathbb{E}\big[J(\mathcal{P}^{(0)}, M^{(0)})\big] \le 8(\ln K + 2)\, J^*,$$
> trong đó $J^*$ là giá trị hàm mục tiêu nhỏ nhất toàn cục của bài toán K-means trên $X$.

**Hệ quả kết hợp với Định lý 1:**
Vì thuật toán Lloyd chạy sau pha khởi tạo K-means++ luôn bảo đảm $J_{\text{final}} \le J(\mathcal{P}^{(0)}, M^{(0)})$ ở mọi thực hiện ngẫu nhiên, lấy kỳ vọng hai vế ta thu được chặn tương tự cho nghiệm cuối cùng:
$$\mathbb{E}\big[J_{\text{final}}\big] \le 8(\ln K + 2)\, J^*.$$

**Hai lưu ý quan trọng khi trả lời hội đồng:**
1. Đây là **chặn theo kỳ vọng** (*in expectation*), **không phải chặn xác định trên mọi lần chạy đơn lẻ**: với một seed đơn lẻ kém may mắn (`n_init = 1`), K-means++ vẫn có thể rơi vào cực tiểu địa phương. Vì vậy trong thực nghiệm (`src/kmeans.py`, `T09`–`T13`), luôn kết hợp K-means++ với **`n_init = 10`** lần khởi tạo độc lập rồi giữ lần có $J$ nhỏ nhất.
2. **Độ phức tạp tính toán**:
   - Pha khởi tạo K-means++ cập nhật tăng dần mảng `closest_dist_sq` (chỉ tính khoảng cách từ $X$ tới tâm mới vừa chọn), nên tốn đúng $O(nKd)$ phép toán — cùng bậc với 1 vòng lặp Lloyd.
   - Mỗi vòng lặp Lloyd tốn $O(nKd)$ để gán cụm và $O(nd)$ để cập nhật tâm. Với $T$ vòng lặp và $R = \text{n\_init}$ lần khởi tạo, tổng độ phức tạp là $O(R \cdot T \cdot nKd)$, hoàn toàn tuyến tính theo $n$ (rất nhanh trên $n = 4.244, d = 7$).

---

## 4. Kiểm chứng thực tế trên `inertia_history_` của `KMeansScratch` (UCI #697)

Để đối chiếu Định lý 1 và phân tích ở Mục 3 trên chính dữ liệu đồ án, ta chạy `KMeansScratch` trên ma trận đã chuẩn hóa `data/processed/features_zscore.csv` ($n = 4.244, d = 7$) với $K = 4$, `RANDOM_STATE = 42`, `max_iter = 300`, `tol = 1e-9`:

| Cấu hình (`K = 4`, `seed = 42`) | `n_iter_` | $J$ vòng 1 ($J^{(1)}$) | $J$ cuối ($J_{\text{final}}$) | $\max_t (J^{(t)} - J^{(t-1)})$ | Nhận xét thực nghiệm |
| :--- | :---: | ---: | ---: | ---: | :--- |
| `init="random"`, `n_init=1` | 16 | `15441.056068` | `11193.676774` | `-2.492e-02` | Giảm nghiêm ngặt; kẹt ở cực tiểu địa phương xấu |
| `init="kmeans++"`, `n_init=1` | 13 | `12692.976669` | `11480.253256` | `-6.780e-03` | $J^{(1)}$ khởi đầu thấp hơn rõ rệt, nhưng 1 lần chạy đơn lẻ vẫn có thể rơi vào cực tiểu địa phương |
| `init="random"`, `n_init=10` | 8 | `13780.979788` | `9521.906771` | `-2.931e-01` | Thoát khỏi cực tiểu địa phương `~11.193` nhờ chạy lại 10 lần |
| `init="kmeans++"`, `n_init=10` | 15 | `10037.146065` | **`9513.505486`** | `-1.364e-01` | Đạt $J$ thấp nhất trong 4 cấu hình (khớp `sklearn` `n_init=10` với `ARI = 0.999844`, `rel_diff = 1.077e-5`) |

- Chuỗi 5 giá trị đầu và 5 giá trị cuối của `inertia_history_` ở cấu hình `init="kmeans++", n_init=1`:
  `[12692.9767, 11924.8782, 11657.8875, 11499.7603, 11488.1140, ..., 11480.3247, 11480.3179, 11480.3072, 11480.2940, 11480.2533]`.
- **Kết luận đối chiếu**: Trong cả 4 cấu hình, $\max_t (J^{(t)} - J^{(t-1)}) < 0$ khẳng định hoàn toàn Định lý 1; đồng thời sự chênh lệch lớn giữa `n_init = 1` (`~11.193–11.480`) và `n_init = 10` (`~9.513–9.522`) minh họa trực tiếp lý do định lý K-means++ mang tính kỳ vọng và cần kết hợp với nhiều lần khởi tạo.

---

## 5. Tóm tắt chứng minh trình bày trên bảng & Ánh xạ sang mã nguồn

### 5.1. Dàn ý trình bày trên bảng (5 phút khi hội đồng hỏi)
1. **Viết bài toán**: $J(\mathcal{P}, M) = \sum_{k=1}^K \sum_{i \in C_k} \|x_i - \mu_k\|_2^2$, nhấn mạnh 2 khối biến $(\mathcal{P}, M)$ tối ưu luân phiên.
2. **Bước 1 (Gán cụm)**: Cố định $M^{(t-1)}$, mỗi điểm $x_i$ chọn tâm gần nhất $\Rightarrow \|x_i - \mu_{c_i^{(t)}}^{(t-1)}\|^2 \le \|x_i - \mu_{c_i^{(t-1)}}^{(t-1)}\|^2 \Rightarrow J^{(t,\text{assign})} \le J^{(t-1)}$.
3. **Bước 2 (Cập nhật tâm — Bổ đề 1)**: Cố định $C_k^{(t)}$, thêm bớt $\bar{x}_k$:
   $\sum_{i \in C_k} \|x_i - \mu\|^2 = \sum_{i \in C_k} \|x_i - \bar{x}_k\|^2 + |C_k|\|\bar{x}_k - \mu\|^2 \ge \sum_{i \in C_k} \|x_i - \bar{x}_k\|^2 \Rightarrow J^{(t,\text{update})} \le J^{(t,\text{assign})}$.
4. **Hội tụ hữu hạn**: Số phân hoạch hữu hạn ($\le K^n$), mỗi phân hoạch gắn duy nhất một bộ tâm và một giá trị $J$; dãy $J$ không tăng và bị chặn dưới bởi $0$ $\Rightarrow$ với quy tắc phá hòa nhất quán, thuật toán dừng sau hữu hạn bước.
5. **Chỉ ra cực tiểu địa phương**: Vẽ nhanh hình chữ nhật $4 \times 2$ gồm 4 điểm $(0,0),(0,2),(4,0),(4,2)$, $K=2$: chia dọc cho $J^*=4$, chia ngang cho điểm cố định $J_{\text{local}}=16$.
6. **Chuyển sang K-means++**: Chọn tâm tiếp theo theo $P(x_i) \propto D(x_i)^2$ làm giảm xác suất kẹt trên hình chữ nhật từ $33{,}3\%$ xuống $10\%$, đạt chặn kỳ vọng $\mathbb{E}[J] \le 8(\ln K + 2)J^*$ (Arthur & Vassilvitskii, 2007), kết hợp `n_init = 10` trong thực nghiệm.

### 5.2. Bảng ánh xạ công thức sang mã nguồn dự án
| Thành phần toán học | Tệp & hàm cài đặt | Ghi chú đối chiếu |
| :--- | :--- | :--- |
| Chuẩn hóa đặc trưng $X$ | `src/features.py`: `ZScoreScaler`, `MinMaxScaler` | Tránh lệch thang đo trong khoảng cách Euclid |
| Khởi tạo K-means++ ($P \propto D(x)^2$) | `src/kmeans.py`: `KMeansScratch._init_kmeanspp` | Cập nhật `closest_dist_sq` tăng dần $O(nKd)$ |
| Bước gán cụm ($\arg\min_k \|x_i - \mu_k\|_2^2$) | `src/kmeans.py`: `KMeansScratch._assign_clusters` | Phá hòa nhất quán bằng `np.argmin` |
| Bước cập nhật tâm & xử lý cụm rỗng | `src/kmeans.py`: `KMeansScratch._update_centers` | Tách điểm có sai số bình phương lớn nhất vào cụm rỗng, giữ $J$ không tăng |
| Theo dõi dãy $J^{(t)}$ và kiểm thử đơn điệu | `src/kmeans.py`: `inertia_history_`; `tests/test_kmeans.py` | Kiểm thử `curr_j <= prev_j + 1e-9` |
| Các chỉ số chọn $K$ & độ ổn định ARI | `src/evaluation.py`: `elbow`, `silhouette`, `davies_bouldin`, `calinski_harabasz`, `stability_ari`, `subsample_stability_ari` | Thuần NumPy, khớp `sklearn.metrics` `< 1e-8` |

---

## 6. Tài liệu tham khảo đối chiếu (khớp `report/slides/refs.bib`)
- **MacQueen, J. (1967)**. *Some methods for classification and analysis of multivariate observations*. Proc. Fifth Berkeley Symposium on Mathematical Statistics and Probability, Vol. 1, pp. 281–297.
- **Lloyd, S. P. (1982)**. *Least Squares Quantization in PCM*. IEEE Transactions on Information Theory, 28(2), 129–137. DOI: `10.1109/TIT.1982.1056489`.
- **Arthur, D., & Vassilvitskii, S. (2007)**. *k-means++: The Advantages of Careful Seeding*. Proc. 18th Annual ACM-SIAM Symposium on Discrete Algorithms (SODA '07), pp. 1027–1035. DOI: `10.5555/1283383.1283494`.
- **Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021)**. *Predict Students' Dropout and Academic Success*. UCI Machine Learning Repository (ID #697). DOI: `10.24432/C5MC89`.
