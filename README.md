# chebrec-lab — Khôi phục nguyên hàm lặp từ hệ số Chebyshev và mô-men biên

Mô phỏng chính xác bài báo **Yevhenii Volynets, "Recovery of iterated
antiderivatives from noisy Chebyshev coefficients and boundary moments"**
(arXiv:2612.28326, nộp 17/12/2026).

Tích phân `q` lần từ một đầu mút cố định đẩy một phần của mỗi mode
Chebyshev cao của đạo hàm cấp `q` vào một đa thức mà hệ số là hữu hạn
**mô-men biên** `M_j`. Mode thứ `k` đóng góp vào `M_j` cỡ `k^{-2j}` —
mỗi lần tích phân tại đầu mút được hai lũy thừa của `k`, không phải một,
nhờ triệt tiêu giữa hai mode kề. Với `q ≥ 3` chính vài con số này, không
phải các mode cao, giới hạn độ chính xác khôi phục từ `N` hệ số Chebyshev
đầu tiên:

- **Phân rã (1.1)**: `f = A^q f^{(q)} + Σ_{j=1}^q M_j(f) φ_{q-j}` với
  `Ag = Jg − L(Jg)` nguyên hàm trung bình không, `φ_d = (1+x)^d/d!`,
  `M_j(f) = −(A^j f^{(q)})(−1)`; hệ số mode
  `b_{jk} = −c(−1)^k(2j−1)!!/∏_{v≤j}(k²−v²)` (Lemma 3.1), và quan hệ
  tam giác (1.2) giữa mô-men và trung bình `L(f^{(q−j)})`.
- **Theorem 2.1**: thêm phép đo `z = GM + η`, `|η_i| ≤ ε_i`, hệ số có
  nhiễu `‖ξ‖₂ ≤ δ` thì sai số minimax `≍ r + h` với `r = N^{1/2−q} + δ`
  và `h` là bán kính max-norm (2.1) của giao hộp/phiến — một bài toán LP
  trong `m = ⌊(q−1)/2⌋` biến.
- **Theorem 2.2**: dữ liệu chính xác, `ℓ` phép đo bổ sung cho tốc độ
  `N^{1/2−2(ℓ+1)}` khi `ℓ < m` và `N^{1/2−q}` khi `ℓ = m`; số phép đo
  tối thiểu đạt tốc độ phần dư là số nguyên lớn nhất nhỏ hơn `q/2`, và
  cận dưới đúng cả với phiếm hàm tuyến tính chọn thích ứng.
- **q = 4**: thay hệ số Chebyshev chính xác cuối cùng bằng mô-men biên
  đầu tiên giảm sai số từ `N^{-3/2}` xuống `N^{-7/2}` — hệ số cải thiện
  cỡ bình phương tổng số phép đo.
- **Corollary 6.3 (dầm cantilever)**: đo độ võng đầu dầm, góc xoay đầu
  dầm hoặc mô-men uốn tại gốc đều cải thiện bậc khôi phục; đo chính xác
  lực cắt tại gốc thì không — nó đọc `−(M_1 + M_1^+)`, không tách được
  `M_1^+` khỏi `M_1`.
- **Cảm biến trong (Mục 7)**: tại điểm trong, đóng góp mode chỉ cỡ
  `k^{-j}` (không triệt tiêu), đuôi cỡ `(sin θ)^j N^{1/2−j}`.

## Cài đặt và chạy

Chỉ dùng thư viện chuẩn Python ≥ 3.10.

```bash
python3 -m unittest discover -s tests -v   # 27 test
python3 benchmarks/bench_chebrec.py         # 15 bảng benchmark (~17 giây)
```

## Nội dung

`chebrec_lab/core.py` cài đặt, với số học `Fraction` chính xác ở mọi đối
tượng hữu tỉ:

- đa thức Chebyshev cơ sở lũy thừa, toán tử `J` (tích phân từ `−1`) và
  `A` (nguyên hàm trung bình không), trung bình có trọng số `L`, phân rã
  (1.1) kiểm chứng tuyệt đối cho `q ≤ 8`, hệ số mode `b_{jk}/c`,
  `b^+_{jk}/c`, truy hồi `μ_i(k) = (A^i T_k)(−1)`, giải hệ tam giác (1.2)
  (ví dụ `q = 6`: `M_1 = L(f^{(5)})`, `M_2 = L(f^{(4)} − f^{(5)})`);
- bán kính LP `h` (2.1) bằng liệt kê đỉnh chính xác, vectơ hạt nhân của
  ma trận đo (cơ chế cận dưới thích ứng: `ℓ < m` luôn còn hướng ẩn),
  hàng cảm biến dầm chính xác trên tọa độ `(M_1..M_4, M_1^+..M_4^+)`;
- số học float chỉ ở phần tiệm cận: chuẩn đuôi `(Σ_{k≥N} b_{jk}²)^{1/2}`,
  sai số trường hợp xấu nhất của phương pháp tuyến tính (Cauchy–Schwarz
  sắc tại từng `x`, cực đại trên lưới), ma trận Gram của Lemma 3.3,
  nhân chứng mô-men không, đuôi cảm biến trong.

## Phát hiện chính (benchmark)

- **Bảng 1 của bài báo tái lập gần như tuyệt đối**: sai số trường hợp
  xấu nhất `q = 6` (chỉ prefix / thêm `M_1` chính xác / thêm `M_1, M_2`)
  tại `N = 16..512` khớp số bài báo với tỉ lệ `0,999–1,0001`, độ dốc
  `1,50/3,51/5,51` đúng bậc `N^{-3/2}/N^{-7/2}/N^{-11/2}` (phần lệch
  0,1% ở cột prefix do cắt đuôi tại `8N` thay vì `32N`).
- **Hệ số cải thiện q = 4 tiến tới `N²/3`**: thay hệ số cuối bằng `M_1`
  cho gain/`N²` = `0,292 → 0,316 → 0,327 → 0,333` tại
  `N = 32/64/128/256` — hằng số `1/3` hiện ra rõ.
- **Cảm biến gần phụ thuộc tuyến tính vô dụng đúng nghĩa đen**: cặp hàng
  `(1,0), (1,N^{-3})` với dung sai `N^{-6}` cho `h` bằng đúng `h` của
  riêng `M_1` chính xác (cảm biến thứ hai không thu hẹp `h` chút nào),
  trong khi cặp tốt `(1,0), (1,1)` nhỏ hơn `2,9×10³–5,2×10⁵` lần —
  mất hai bậc hội tụ như bài báo nói, và tỉ lệ `h` còn lớn hơn tỉ lệ
  sai số `~0,11N²` của bài báo vì `h` của cặp tốt chìm dưới sàn phần dư
  `r = N^{-11/2}`.
- **Hằng số ẩn `C_q` phình nhanh theo `m`**: trị riêng nhỏ nhất của Gram
  Lemma 3.3(a) là `0,186 / 0,0141 / 9,2×10^{-4} / 5,4×10^{-5} /
  3,2×10^{-6}` cho `m = 1..5` (giảm ~13–17 lần mỗi mô-men thêm), và
  chuẩn đầu vào kê mô-men xen dấu lớn gấp `11 / 50 / 216` lần thang
  `max_j |u_j|/w_j` tại `m = 2/3/4` — bậc tối ưu nhưng hằng số xấu đi
  cấp số nhân theo `q`.
- **Nhân chứng mô-men không ổn định**: `|U(Sz)|/ρ` với `ρ = N^{1/2−q}`
  giữ `0,15–0,25` cho `q = 3..8`, `N = 64..512` (Lemma 3.3(d) không phải
  hiện tượng biên).
- **Hằng số phần dư chẵn/lẻ lệch nhau một bậc**: `k^q‖E_k‖_∞` tiến tới
  `1,80 / 4,79 / 15,96 / 55,88` cho `q = 2/4/6/8` nhưng chỉ
  `0,77 / 0,78` cho `q = 3/5` — khi `q` chẵn, hạng mô-men đầu tiên bị
  bỏ `j = m+1` có `2j = q` nên đóng góp cùng bậc `k^{-q}` với hệ số
  `(2m+1)!!` lớn; `q` lẻ thì `2j = q+1`, nhỏ hơn một bậc.
- **Chuẩn đuôi có hằng số giới hạn tường minh**: tỉ lệ chuẩn đuôi/`w_j`
  tiến tới `c(2j−1)!!/√(4j−1)` = `0,461 / 0,905 / 3,609` cho `j = 1/2/3`.
- **Cảm biến trong mất đúng một lũy thừa**: `k^j|τ_{lk}|` bị chặn
  (`~0,75/0,38/0,56` cho `j = 1/2/3` tại `θ = π/3`) trong khi đầu mút
  `k^{2j}|μ_j(k)| → (2j−1)!!`; chuẩn đuôi trong chia cho
  `(sin θ)^j N^{1/2−j}` gần như không phụ thuộc `θ`
  (`~0,555` cho `j = 1`, `~0,326` cho `j = 2`).
- **Sàn nhiễu δ nuốt phần dư rất sớm**: tại `q = 6, N = 256`, phần dư
  `N^{-11/2} ≈ 5,7×10^{-14}` nên mọi `δ ≥ 10^{-9}` đều là sàn sai số —
  đo thêm mô-men chỉ đáng khi nhiễu hệ số cũng nhỏ tương ứng.
- **Hàng cảm biến dầm kiểm chứng tuyệt đối** trên mode `k = 0..24`;
  hướng ẩn `(t,0,0,0,−t,0,0,0)` cho lực cắt đọc `0` nhưng mô-men gốc
  `−2t`, võng đầu `−8t/3`, xoay đầu `−2t` — cơ chế Corollary 6.3.

## English summary

Exact `Fraction` simulation of Volynets' minimax recovery of iterated
antiderivatives from noisy Chebyshev coefficients and boundary moments
(arXiv:2612.28326): the decomposition (1.1) and modal coefficients
`b_{jk} ~ k^{-2j}` (Lemma 3.1), the LP radius `h` of Theorem 2.1 by exact
vertex enumeration, the measurement-count rates of Theorem 2.2
(`m = floor((q-1)/2)`), worst-case errors of the linear method reproducing
the paper's Table 1 to a ratio of 0.999–1.0001 with slopes 1.50/3.51/5.51,
the `q = 4` coefficient-for-moment swap gaining `~N^2/3`, near-dependent
sensor rows losing two orders (their `h` equals that of `M_1` alone),
Gram constants `gamma_q` decaying ~15x per extra moment, the zero-moment
witness, interior-sensor `k^{-j}` vs endpoint `k^{-2j}` decay, and exact
cantilever-beam sensor rows (Corollary 6.3: root shear force cannot help).
27 unit tests, 15 benchmark tables, standard library only.
