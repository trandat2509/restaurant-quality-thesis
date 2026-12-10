"""Tổng quan một nhà hàng và các chuỗi cảnh báo đang xem."""
from html import escape

import streamlit as st

from dung_chung.bo_cuc import huy_hieu, thang_nam, the_so
from ket_noi.trang_thai import ASPECT_NAMES, content_scope, master_scope, monthly_scope, require_part
from src.alerts.tang2.view_trend_alerts import (
    baseline_display_rate, comparison_months, empty_message, increase_display_pp, is_p_chart, pct,
    problem_count,
)
from src.alerts.view_content_alerts import ten_su_co
from tang_2.chi_tiet import hien_bieu_do


def hien_trang(ctx, filters, chuyen_muc, gom_moi_thang=False):
    restaurant = filters['restaurant']
    trends = monthly_scope(ctx, filters)
    chains = [comparison_months(row) for row in trends.to_dict('records')]
    months = tuple(sorted({item['month'] for chain in chains for item in chain}))
    # Không có cảnh báo tầng 2 thì tổng hợp cảnh báo tầng 1 trên các tháng có nhận xét.
    thay_the = gom_moi_thang and not months
    if thay_the:
        months = tuple(sorted(master_scope(ctx, filters).review_month.unique()))
        mo_tang_1 = {'month': filters.get('start') or ''}
    else:
        mo_tang_1 = {'scope': (restaurant, months)}
    alerts = content_scope(ctx, {'restaurant': restaurant, 'months': months})
    reflections = incidents = alerts
    confirmed = pending = None
    if ctx.get('t1') is not None:
        reflections = alerts.loc[alerts.record_type.eq('aspect_reflection')]
        incidents = alerts.loc[alerts.record_type.eq('a8_incident')]
        confirmed = incidents.loc[incidents.review_status.eq('DA_DUYET'), 'review_id'].nunique()
        pending = incidents.loc[incidents.review_status.ne('DA_DUYET'), 'review_id'].nunique()

    left, middle, right = st.columns(3)
    with left:
        count = trends.aspect.nunique() if not trends.empty else 0
        the_so('Khía cạnh có cảnh báo xu hướng', count if ctx.get('t2') is not None else None,
               'Cảnh báo tầng 2', 'yellow')
    with middle:
        the_so('Sự cố đã xác nhận', confirmed, 'Cảnh báo tầng 1 · A8', 'red')
    with right:
        the_so('Sự cố cần xem xét', pending, 'Cảnh báo tầng 1 · A8')

    with st.container(border=True, key='tong_quan_xu_huong'):
        st.subheader('Diễn biến phản ánh tiêu cực')
        if require_part(ctx, 't2'):
            if not chains:
                coverage = monthly_scope(ctx, filters, coverage=True)
                st.info(empty_message(coverage.to_dict('records')))
            else:
                row = trends.iloc[0]
                st.markdown(f'<div class="dau-the"><strong>{escape(row["aspect_name"])}</strong>'
                            f'{huy_hieu(row["level_title"], row["level"])}</div>', unsafe_allow_html=True)
                st.caption(f"Tháng {thang_nam(row['month'])} so với {row['baseline_months']} tháng liền trước.")
                left, middle, right = st.columns(3)
                with left:
                    the_so('Tỷ lệ tháng cảnh báo', pct(row['complaint_rate']),
                           f"{problem_count(row)}/{row['review_count']} nhận xét", 'teal')
                with middle:
                    the_so('Mốc tham chiếu', pct(baseline_display_rate(row)),
                           f"{row['baseline_months']} tháng trước"
                           + (' · đã làm trơn' if is_p_chart(row) else ''))
                with right:
                    # Mức tăng tính trên đúng mốc đang hiển thị, nếu không ba thẻ số sẽ lệch nhau.
                    tang = increase_display_pp(row) if is_p_chart(row) else float(row['increase_pp'])
                    the_so('Mức tăng', f"{tang:+.1f}", 'điểm phần trăm', row['level'])
                hien_bieu_do(chains[0], baseline_display_rate(row), row['level'])
                target = (restaurant, row['aspect'], row['month'], int(row['baseline_months']))
                st.button('Xem cảnh báo tầng 2 →', key='tong_quan_xem_xu_huong',
                          on_click=chuyen_muc, args=('Cảnh báo tầng 2',), kwargs={'trend': target})

    if thay_the:
        pham_vi = f"tháng {thang_nam(filters['start'])}" if filters.get('start') else 'tất cả các tháng có nhận xét'
        st.caption(f'Chưa có cảnh báo tầng 2 · Hai khung dưới tổng hợp cảnh báo tầng 1 của {pham_vi}.')
    elif months:
        st.caption('Hai khung dưới tổng hợp các tháng thuộc chuỗi xu hướng · '
                   + ', '.join(map(thang_nam, months)))
    with st.container(key='tong_quan_bo_sung'):
        left, right = st.columns([1.12, 1])
        with left.container(border=True, key='tong_quan_khia_canh'):
            st.markdown('### Phản ánh theo khía cạnh')
            if require_part(ctx, 't1'):
                if not months:
                    st.info('Chưa có chuỗi xu hướng để tổng hợp.')
                elif reflections.empty:
                    st.info('Không có phản ánh tiêu cực theo khía cạnh.' if thay_the else
                            'Không có phản ánh theo khía cạnh trong các chuỗi đang xét.')
                else:
                    counts = reflections.groupby('aspect').review_id.nunique().nlargest(len(ASPECT_NAMES) if thay_the else 3)
                    maximum = int(counts.max())
                    bars = []
                    for aspect, count in counts.items():
                        name = escape(ASPECT_NAMES.get(aspect, aspect))
                        bars.append(f'<div class="hang-phan-anh"><span>{name}</span>'
                                    f'<div class="nen-thanh"><i style="width:{100 * count / maximum:.1f}%"></i></div>'
                                    f'<strong>{int(count):,}</strong></div>')
                    st.markdown('<div class="phan-anh">' + ''.join(bars) + '</div>',
                                unsafe_allow_html=True)
            st.button('Xem chi tiết →', key='tong_quan_xem_khia_canh', on_click=chuyen_muc,
                      args=('Cảnh báo tầng 1',), kwargs={**mo_tang_1, 'focus': 'aspect'})

        with right.container(border=True, key='tong_quan_a8'):
            st.markdown('### Sự cố nghiêm trọng')
            if require_part(ctx, 't1'):
                if not months:
                    st.info('Chưa có chuỗi xu hướng để tổng hợp.')
                elif incidents.empty:
                    st.info('Không có sự cố nghiêm trọng xảy ra.')
                else:
                    names = sorted({name for codes in incidents.incident_types for name in ten_su_co(codes)})
                    st.markdown(f'<div class="dong-a8"><strong>{incidents.review_id.nunique():,} bình luận '
                                f'ghi nhận sự cố</strong>{huy_hieu(f"{confirmed} đã xác nhận", "red")}</div>',
                                unsafe_allow_html=True)
                    st.caption(' · '.join(names))
            st.button('Xem chi tiết →', key='tong_quan_xem_a8', on_click=chuyen_muc,
                      args=('Cảnh báo tầng 1',), kwargs={**mo_tang_1, 'focus': 'a8'})
