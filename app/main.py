"""Chạy từ thư mục gốc dự án: python -m streamlit run app/main.py."""
from pathlib import Path
import sys

APP = Path(__file__).resolve().parent
ROOT = APP.parent
for path in (ROOT, APP):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import streamlit as st

from dung_chung.bo_cuc import khoi_tao, tieu_de
from dung_chung.bo_loc import chon_nha_hang, hien_bo_loc
from ket_noi.trang_thai import _nap, nap_du_lieu, require_part
from nha_hang.danh_sach import hien_trang as hien_nha_hang
# from tai_khoan import yeu_cau_dang_nhap
from tang_1.danh_sach import hien_trang as hien_tang_1
from tang_2.danh_sach import hien_trang as hien_tang_2
from tong_quan.trang import hien_trang as hien_tong_quan

TRANG = {
    'Tổng quan': (hien_tong_quan, 'Theo dõi phản ánh và sự cố trong phạm vi đã chọn.'),
    'Nhà hàng': (hien_nha_hang, 'Xem thông tin nhà hàng và đọc nhận xét của khách hàng.'),
    'Cảnh báo tầng 1': (hien_tang_1, 'Xem những bình luận cần chú ý của nhà hàng đang chọn.'),
    'Cảnh báo tầng 2': (hien_tang_2, 'Theo dõi diễn biến phàn nàn theo từng tháng.'),
}
TRANG_XU_HUONG = ('Tổng quan', 'Cảnh báo tầng 2')
# Mỗi nguồn dữ liệu có một nhóm điều hướng riêng: khoá của nhóm và thư mục kết quả.
KHO_CHINH = 'Kho dữ liệu chính'
NGUON = {KHO_CHINH: ('dieu_huong', ROOT)}
# Bản web đặt kết quả Huế trong dự án; trên máy thư mục này nằm cạnh dự án.
for hue in (ROOT / 'thuc_nghiem_hue', ROOT.parent / 'thuc_nghiem_hue'):
    if (hue / 'data/system/foody_v01/system_manifest.json').is_file():
        NGUON['Thực nghiệm Huế'] = ('dieu_huong_hue', hue)
        break


def dat_lai_chuoi():
    for key in ('tang1_chuoi', 'tang1_thang', 'tang1_uu_tien', 'tang2_muc_tieu'):
        st.session_state.pop(key, None)


def chon_nguon(nguon):
    """Chọn trang ở nhóm này thì bỏ chọn ở nhóm kia."""
    dat_lai_chuoi()
    st.session_state['nguon_dang_xem'] = nguon
    for ten, (key, _) in NGUON.items():
        if ten != nguon:
            st.session_state[key] = None


def chuyen_muc(page, scope=None, focus=None, trend=None, month=None):
    dat_lai_chuoi()
    nguon = st.session_state.get('nguon_dang_xem', KHO_CHINH)
    st.session_state[NGUON[nguon][0]] = page
    if scope and scope[1]:
        st.session_state['tang1_chuoi'] = scope
        st.session_state['tang1_thang'] = 'chuoi'
        st.session_state['tang1_khia_canh'] = ''
    elif month is not None:
        st.session_state['tang1_thang'] = month
        st.session_state['tang1_khia_canh'] = ''
    if focus:
        st.session_state['tang1_uu_tien'] = focus
    if trend:
        st.session_state['tang2_muc_tieu'] = trend


khoi_tao(APP)
menu = st.sidebar.empty()
# yeu_cau_dang_nhap()
with menu.container():
    st.markdown('### Cảnh báo nhà hàng')
    st.caption('Chất lượng dịch vụ')
    for ten, (key, _) in NGUON.items():
        st.radio('Điều hướng' if ten == KHO_CHINH else f'**{ten}**', list(TRANG), key=key,
                 index=0 if ten == KHO_CHINH else None, on_change=chon_nguon, args=(ten,))
    if st.button('Làm mới dữ liệu'):
        _nap.clear()
        st.rerun()

nguon = st.session_state.get('nguon_dang_xem', KHO_CHINH)
page = st.session_state[NGUON[nguon][0]]
view, description = TRANG[page]
tieu_de(page if nguon == KHO_CHINH else f'{page} · {nguon}', description)
ctx = nap_du_lieu(NGUON[nguon][1])
if not require_part(ctx, 'system'):
    st.stop()

# Hiện bộ lọc ở đầu trang để cùng nằm trong vùng xem với số liệu.
if page in TRANG_XU_HUONG:
    restaurant_col, month_col = st.columns([1.15, 1])
    with restaurant_col:
        restaurant_id = chon_nha_hang(ctx)
    if restaurant_id is not None:
        with month_col:
            filters = hien_bo_loc(ctx, restaurant_id)
elif page == 'Cảnh báo tầng 1':
    restaurant_col, *controls = st.columns([1.17, 0.94, 1])
    with restaurant_col:
        restaurant_id = chon_nha_hang(ctx)
    filters = {'restaurant': restaurant_id}
else:
    restaurant_id = chon_nha_hang(ctx)
    filters = {'restaurant': restaurant_id}

if restaurant_id is None:
    st.info('Chưa có nhà hàng trong dữ liệu System.')
    st.stop()

if page == 'Tổng quan':
    # Dữ liệu Huế chưa đủ cho tầng 2 nên Tổng quan lấy cảnh báo tầng 1 của mọi tháng.
    view(ctx, filters, chuyen_muc, gom_moi_thang=nguon != KHO_CHINH)
elif page == 'Cảnh báo tầng 1':
    view(ctx, filters, controls)
else:
    view(ctx, filters)
