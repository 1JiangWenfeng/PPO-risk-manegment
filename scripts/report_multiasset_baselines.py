"""Export a Chinese report, workbook and figures from sealed baseline accounts."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import openpyxl
from openpyxl.styles import Font, PatternFill
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
LABELS={'equity_only':'股票ETF单资产','treasury_only':'国债ETF单资产','gold_only':'黄金ETF单资产',
        'stock60_bond40':'60%股票＋40%国债','stock40_bond40_gold20':'40%股票＋40%国债＋20%黄金','equal_three':'股债金各1/3'}
FIELDS=[
('date','观察日','本地日文件日历，不冒称交易所认证日历'),
('code','证券代码','固定510300.SH、511010.SH、518880.SH'),
('asset_class','经济暴露','equity / treasury / gold'),
('raw_close','来源收盘价','本地为原表close；黄金为包内QFQ收盘，不声称原价'),
('adj_factor','来源复权因子','本地按原表使用；黄金设1只表示不再叠加复权'),
('analysis_price','研究分析价格','本地close×factor；黄金包内QFQ收盘'),
('unit_price','归一化研究单位价格','analysis_price / 首共同观察日analysis_price'),
('volume_lots','成交量（手）','按来源表头映射，业务认证未闭合'),
('amount_cny','成交额（元）','本地千元×1000；黄金原表元'),
('available_at','假设可用时点','观察日18:00+08:00，仅研究约定'),
('availability_verified','供应商时点认证','本轮全部False，不伪造真实交付日志'),
('tradable','研究成交允许标记','当日量额均正；不等于真实可成交证据'),
('source / source_row / source_sha256','来源定位','原文件或ZIP成员、行号、SHA256'),
('start_date / end_date','收益起止日','每行三资产使用完全相同端点'),
('510300.SH / 511010.SH / 518880.SH','收益列','小数收益，0.01表示1%，不是价格或百分点'),
('quantity_*','研究单位持仓','不是交易所真实ETF份额，不支持直接生成实盘订单'),
('cash / nav / fees','资金与净值','研究金额元；费用每边0.0005×成交金额'),
('two_way_turnover','双边换手','当日成交金额绝对值合计 / 成交前NAV'),
]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run',type=Path)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();run=args.run.resolve();out=args.output.resolve()
    if out.exists():raise ValueError('Use a fresh report directory')
    out.mkdir(parents=True)
    load=lambda n:json.loads((run/n).read_text(encoding='utf-8'))
    manifest=load('manifest.json')
    for rel,digest in manifest['outputs'].items():
        if hashlib.sha256((run/rel).read_bytes()).hexdigest()!=digest:raise ValueError('Unsealed output '+rel)
    c=load('config.json');m=load('metrics.json');annual=load('annual_metrics.json');a=load('acceptance.json');status=load('status.json')
    panel=pd.read_parquet(run/'unified_panel.parquet')
    daily=pd.read_csv(run/'daily_returns.csv',float_precision='round_trip')
    summaries=[];annual_rows=[];accounts=[];orders=[]
    for k,v in m.items():
        summaries.append({'组合':LABELS[k],'年化净收益':v['annual_return'],'夏普':v['sharpe'],
            '年化波动':v['annual_volatility'],'实现日CVaR95':v['daily_cvar95'],'最大回撤':v['max_drawdown'],
            '累计净收益':v['total_return'],'累计费用元':v['fees'],'年化双边换手':v['annual_two_way_turnover'],
            '平均股票权重':v['average_weights']['510300.SH'],'平均国债权重':v['average_weights']['511010.SH'],
            '平均黄金权重':v['average_weights']['518880.SH'],'平均现金权重':v['average_cash_weight']})
        book=pd.read_csv(run/k/'ledger.csv',float_precision='round_trip');book.insert(0,'组合',LABELS[k]);accounts.append(book)
        order=pd.read_csv(run/k/'orders.csv',float_precision='round_trip');order.insert(0,'组合',LABELS[k]);orders.append(order)
        for y,vv in annual[k].items():
            block=book[book.date.str.startswith(y)]
            # Independent year-boundary check; the ledger never resets in January.
            chained=np.prod(1+block.daily_return)-1
            if abs(chained-vv['total_return'])>1e-10:raise ValueError('Annual boundary failure')
            annual_rows.append({'组合':LABELS[k],'年份':y,'观察日':vv['days'],'区间净收益':vv['total_return'],
                '夏普':vv['sharpe'],'实现日CVaR95':vv['daily_cvar95'],'年内最大回撤':vv['max_drawdown']})
    workbook=out/'股债金统一数据与基准组合.xlsx'
    notes=pd.DataFrame([
        ('性质','已查看历史的未认证研究，不是盲测或实盘可用结果'),
        ('范围','2022-01-04至2026-09-30，固定三个ETF代理、六个账户'),
        ('时点','当日18:00信号，次观察日15:00按收盘代理成交；时点为研究假设'),
        ('单位','复权研究单位；非真实份额，不建模真实整手/分红现金事件'),
        ('费用','买入/卖出均5bp，现金收益0，期末市值估值不强制平仓'),
        ('风险','CVaR为净收益事后统计，无CVaR硬约束、PPO或参数搜索'),
        ('收益列','均为小数；空首日收益没有填0；账户首日持币回报0另计'),
        ('日历','文件观察日历，三资产无缺行；非交易所独立认证'),
    ],columns=['项目','说明'])
    with pd.ExcelWriter(workbook,engine='openpyxl') as writer:
        for title,frame in [('说明',notes),('组合汇总',pd.DataFrame(summaries)),('分年评价',pd.DataFrame(annual_rows)),
            ('统一行情',panel),('同步日收益',daily),('同步周收益',pd.read_csv(run/'weekly_returns.csv')),
            ('信息执行时点',pd.read_csv(run/'schedule.csv')),('逐日账户',pd.concat(accounts)),
            ('订单与未成交',pd.concat(orders)),('字段字典',pd.DataFrame(FIELDS,columns=['字段','含义','口径']))]:
            frame.to_excel(writer,sheet_name=title,index=False)
        for sheet in writer.book:
            sheet.freeze_panes='A2';sheet.auto_filter.ref=sheet.dimensions
            for cell in sheet[1]:cell.font=Font(bold=True,color='FFFFFF');cell.fill=PatternFill('solid',fgColor='173B59')
            for col in sheet.columns:
                letter=col[0].column_letter
                sheet.column_dimensions[letter].width=min(58,max(14,len(str(col[0].value))*1.5+2))
                for cell in col[1:]:
                    if isinstance(cell.value,float):cell.number_format='0.000000'
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans']
    plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,1,figsize=(11,8),sharex=True)
    for book in accounts:
        name=book['组合'].iloc[0];x=pd.to_datetime(book.date);nav=book.nav/c['initial_cash']
        axes[0].plot(x,nav,label=name,lw=1.2)
        peak=np.maximum.accumulate(np.r_[1.,nav])[1:]
        axes[1].plot(x,100*(nav/peak-1),label=name,lw=1.1)
    axes[0].set_ylabel('扣费累计净值');axes[1].set_ylabel('最大净值以来回撤（%）')
    axes[0].set_title('三资产固定基准｜2022-01-04—2026-09-30｜每边5bp｜未认证研究')
    axes[0].legend(fontsize=8,ncol=2)
    for ax in axes:ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/'净值与回撤.png',dpi=150);plt.close(fig)
    corr=daily[['510300.SH','511010.SH','518880.SH']].corr()
    corr.to_csv(out/'同步收益相关性.csv',encoding='utf-8-sig')
    lines=['# 股债金统一数据集与基准组合验收报告','',
        '日期：2026-11-21。状态：**统一数据与研究账户工程验收通过；供应商数据时点、业务语义及真实执行准入仍未认证。**',
        '用户授权建立数据集并运行基准组合；本轮无训练、PPO、CVaR约束、优化搜索或模型晋升。',
        '', '## 1. 交付范围','',
        '固定510300.SH（股票宽基代理）、511010.SH（国债ETF）、518880.SH（黄金ETF）。股票端用于配置基准，不替代或冒充旧行业因子评分组合。代码及权重在读取新组合绩效前固定。',
        f'区间{c["start"]}至{c["end"]}，{len(panel)}行三资产行情，{status["daily_return_rows"]}条同步日收益、{status["weekly_return_rows"]}条周收益，{status["signals"]}组信号/执行日期；六个连续账户各1150日。2024以后已被查看，全部历史结果仅作描述性研究。',
        '', '## 2. 同步数据与来源','',
        '读取1150份本地日CSV中的两个指定代码，加上ZIP黄金QFQ成员。1151个原文件的SHA在读取及运行后保持一致；黄金ZIP仍与先前审计的7bc6ee0c…9726一致。源数据只读，不复制入Git。',
        '本地股票/国债使用close×adj_factor，黄金使用包内QFQ收盘、不再叠加复权。三条研究价格在首共同观察日归一化为1。本地成交额千元×1000，黄金成交额按包内元映射。',
        '日历由本地文件日期确定，三资产每个观察日都有正价格，未删除任何缺行日、未补零或未来反填。每行收益都由同一个start_date和end_date的价格计算；旧ZIP中债指数及其日/周收益没有用于本轮风险或收益矩阵。',
        '周收益由共同周末端点生成，最后截至9月30日的周边界不是完整周，单列标记。周收益用于查看；绩效统一按1150条账户日回报统计，其中首日持币收益0，不混入资产日收益表。',
        '', '## 3. 字段与时点契约','', '| 字段 | 含义 | 口径 |','|---|---|---|']
    lines.extend('| '+' | '.join(r)+' |' for r in FIELDS)
    lines += ['', '当日18:00可用是沿用的研究假设，所有availability_verified均为False。242条信号的执行时间均严格晚于信号可用时间，订单数量只用信号日账户和价格计算；首个信号2022-01-04，首笔执行2022-01-05。',
        '因子模型和宏观变量均未进入本轮固定权重基准。月度发布日期缺失、CPI短历史等资料保留隔离；未编造公布时点。历史复权因子的供应商修订问题仍未闭合，不能把代码的前缀因果性解释成原始数据绝无事后修订。',
        '', '## 4. 账户口径与验收','',
        '初始100万元、现金收益0、买卖各5bp。初始日和完整观察周末发信号，次观察日收盘执行；目标研究单位数=NAV×固定权重÷(1+费率)÷信号日价格，向下取1e-8单位。先卖后买，资金不足按同比例缩减买单；差额记录后取消，不使用次日价格重新优化目标。期末按市值估值，不强制平仓。',
        '账户按复权研究单位核算，费用从现金支付；这没有认证真实ETF整手、分红到账、交易状态、T+1或真实成交可得性。约0.14%的全期平均现金包含首日全现金与费用准备/舍入，不是主动现金策略。',
        '独立审计从持久化原始观测、订单、成交和每日账户重建，不调用生产模拟器；核对同步端点、费用、资金缩放、冻结数量、跨日现金/数量、净值、净收益以及RU形式CVaR。',
        '| 账户 | 日数 | 成交笔数 | 订单记录 | 未完全成交记录 | 最大现金/净值复核差（元） |','|---|---:|---:|---:|---:|---:|']
    for k,v in a['accounts'].items():
        lines.append(f'| {LABELS[k]} | {v["ledger_rows"]} | {v["trades"]} | {v["orders"]} | {v["unfilled_order_rows"]} | {v["max_cash_nav_residual"]:.3g} |')
    lines += ['', '订单数包含零变化指令；未完全成交指原指令与成交之差大于2e-8研究单位，不等同于流动性拒单，现金上限及舍入差额均保留。',
        '', '## 5. 全期扣费结果','',
        '年化252日，夏普使用算术日均收益/样本标准差×sqrt(252)、无风险利率0；年化收益为几何口径。CVaR取净收益损失最差5%的精确尾部质量，边界样本分数加权。CVaR为事后实现风险，未施加约束。',
        '| 组合 | 年化净收益 | 夏普 | 年化波动 | 日CVaR95 | 最大回撤 | 累计费用（元） |','|---|---:|---:|---:|---:|---:|---:|']
    for k,v in m.items():
        lines.append(f'| {LABELS[k]} | {v["annual_return"]:.2%} | {v["sharpe"]:.3f} | {v["annual_volatility"]:.2%} | {v["daily_cvar95"]:.3%} | {v["max_drawdown"]:.2%} | {v["fees"]:,.2f} |')
    lines += ['',f'![净值与回撤]({(out/"净值与回撤.png").as_posix()})','',
        '40/40/20相对60/40股债：夏普0.201→0.696，日CVaR1.499%→1.242%，回撤−18.20%→−9.61%。这是股票减20个百分点、增加20%黄金的整体配置差异，并非等风险比较、因子alpha或PPO效果。',
        '三类等权夏普0.912，但日CVaR1.411%、回撤−11.98%，均弱于40/40/20的尾部/回撤结果。更高夏普不代表所有风险更低。纯国债夏普2.024且尾部最低，但收益、风险暴露及收益来源不同；不能只凭夏普挑正式方案。',
        '黄金期间年化20.85%，是本样本配置收益的重要背景；不能外推未来延续。股票单资产几何年化−0.20%与算术夏普+0.079可以同时成立，源于复利和算术均值的口径差异。无统计显著性声明，无样本外胜出或正式最优晋升。',
        '', '## 6. 分年结果','',
        '下表为各自然年在连续账户中的区间净收益，不是统一长度年化；2026仅截至9月30日。年内回撤在工作簿中单列，不替代跨年全期回撤。',
        '| 年份 | 股票 | 国债 | 黄金 | 60/40股债 | 40/40/20股债金 | 三类等权 |','|---|---:|---:|---:|---:|---:|---:|']
    for y in next(iter(annual.values())):
        lines.append('| '+y+' | '+' | '.join(f'{annual[k][y]["total_return"]:.2%}' for k in LABELS)+' |')
    lines += ['', '同步日收益全窗口相关性仅用于描述，不用于本轮配置决策：','',
        '| 资产对 | 相关系数 |','|---|---:|']
    for i,j in [(0,1),(0,2),(1,2)]:lines.append(f'| {corr.columns[i]} / {corr.columns[j]} | {corr.iloc[i,j]:.4f} |')
    lines += ['', '## 7. 测试与限制','',
        '新增14项定向测试通过，覆盖缺行拒绝、因果前缀、次日价格跳变、资金不足缩单、不可交易订单取消、精确尾部CVaR、独立持久化审计及收益/账本/订单篡改检测。合并既有账户、评价、调度和账本回归共61项通过；不是一次全仓测试。',
        '测试留痕：首轮10项通过但pytest缓存不可写；首次持久化测试因临时目录父目录不存在出现4项环境错误，创建独立父目录后14项通过，最终相关61项通过。生产基准仅执行一次，无生产失败或参数重试。',
        '工程验收已通过；严格数据认证和实盘准入未通过。缺口包括供应商历史时点/修订、复权/公司行为、官方交易日历/历史身份、真实份额交易规则与费用证据。PPO、原股票因子组合接入、CVaR约束、期权和实时系统均不在本轮实现范围。',
        '', '## 8. 交付与复现','',
        f'- 冻结运行：`{run.as_posix()}`。',
        f'- 可筛选工作簿：[股债金统一数据与基准组合.xlsx]({workbook.as_posix()})，10个工作表。',
        '- 主数据：unified_panel.parquet、unit_prices.csv、daily_returns.csv、weekly_returns.csv、calendar.csv、schedule.csv。',
        '- 审计：source_manifest.json、acceptance.json、manifest.json；每账户ledger/trades/orders.csv；metrics.json及annual_metrics.json。',
        '- 配置与协议：configs/multiasset-baselines.json、docs/多资产统一数据与基准组合实施协议.md。',
        '- 运行入口：D:/python/python.exe scripts/run_multiasset_baselines.py --output artifacts/multiasset-baselines/新的运行名。',
        '- 完成态只读验收：D:/python/python.exe scripts/audit_multiasset_baselines.py artifacts/multiasset-baselines/unified-v1。',
        '- 本轮交付完成；后续可在该统一数据契约上设计有限的风险控制或PPO对照，不按这些结果反复修改权重。','']
    report=ROOT/'docs/股债金统一数据集与基准组合验收报告.md'
    report.write_text('\n'.join(lines),encoding='utf-8')
    book=openpyxl.load_workbook(workbook,read_only=True,data_only=True)
    check={s:book[s].max_row-1 for s in book.sheetnames};book.close()
    if check['统一行情']!=3450 or check['逐日账户']!=6900 or len(check)!=10:raise ValueError('Workbook validation failed')
    files=[p for p in out.iterdir() if p.is_file()]+[report,Path(__file__)]
    (out/'report-manifest.json').write_text(json.dumps({'workbook_rows':check,'annual_chain_checks':30,
        'files':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'report':str(report),'workbook':str(workbook),'sheets':check},ensure_ascii=False))


if __name__=='__main__':main()
