"""Apply only the supplied editorial change list to the frozen v1.4 source."""
from pathlib import Path
import shutil,json,hashlib,re,difflib
from zipfile import ZipFile
from xml.etree import ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'docs/reports/multiasset-risk-balanced-v13'
DST=ROOT/'docs/reports/multiasset-risk-v14-word-revision'
OUT=ROOT/'artifacts/report-v14-word-revision'
WORD=Path(r'C:\Users\jwf19\Desktop\v1.4_合并修改建议稿.docx')
PDF=Path(r'C:\Users\jwf19\Desktop\多资产配置风险管理研究报告_v1.4.pdf')


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    assert sha(PDF)==sha(ROOT/'artifacts/report-balanced-v13/main.pdf')
    DST.mkdir(exist_ok=False);OUT.mkdir(exist_ok=False)
    shutil.copy2(PDF,OUT/'v1.4修改前备份.pdf')
    for p in SRC.glob('*.tex'):shutil.copy2(p,DST/p.name)
    shutil.copytree(SRC/'figures',DST/'figures')
    ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    with ZipFile(WORD) as z:root=ET.fromstring(z.read('word/document.xml'))
    paras=[''.join(p.itertext()) for p in []]
    paras=[''.join(n.text or '' for n in p.findall('.//w:t',ns)) for p in root.findall('.//w:p',ns)]
    (OUT/'word建议全文.txt').write_text('\n'.join(paras),encoding='utf-8')
    edits=[]
    def change(file,old,new):
        p=DST/file;s=p.read_text(encoding='utf-8');assert s.count(old)==1,(file,old,s.count(old))
        p.write_text(s.replace(old,new),encoding='utf-8');edits.append(dict(file=file,old=old,new=new))
    def tex(s):return s.replace('%',r'\%').replace('CVaR0.95',r'CVaR$_{0.95}$')
    change('main.tex','机器学习驱动的多资产配置与 CVaR 尾部风险控制',paras[5])
    change('main.tex','——基于 A 股、国债与黄金的实证研究',paras[6])
    s=(DST/'main.tex').read_text(encoding='utf-8')
    old=s.split('\\begin{abstract}\n')[1].split('\n\\par\\vspace')[0]
    change('main.tex',old,tex(paras[8]))
    change('main.tex','多因子模型；资产配置；PPO；条件风险价值；HMM；尾部风险',paras[10])
    change('main.tex',r'\small\leftmark\hfil',r'\small\rightmark\hfil')
    change('main.tex',r'\markboth{\thesection\quad #1}{}',r'\markboth{\thesection\quad #1}{\thesection\quad #1}')
    changes={
    'background.tex':[
      ('研究重点是比较三种完整方案的收益、夏普比率和尾部风险，并结合持仓解释差异。','本文比较三种方案的收益、夏普比率和尾部风险，并结合各方案的实际持仓讨论结果。'),
      ('这些研究说明，筛选不仅决定入选名单，也影响后续可形成的风险组合。','筛选结果决定哪些证券进入后续的组合构建。'),
      ('这些方法分别从预测、相关关系和市场趋势改进风险估计，也说明历史情景不必始终采用相同权重。',''),
      ('奖励惩罚使策略更重视损失，CVaR约束则规定给定情景下允许承担多少风险。','PPO的奖励对最大回撤扩大施加惩罚，CVaR约束为组合的情景风险设定上限。')],
    'theory.tex':[
      (r'参数$\lambda$决定较远期反馈的影响程度，用来平衡估计的稳定性与及时性。',r'参数$\lambda$调节较远期时序差分残差的权重，用于平衡优势估计的偏差与方差。'),
      (r'PPO通过限制新旧策略的概率比，缓和一次更新造成的策略变化\cite{ppo}。',r'PPO在代理目标函数中裁剪新旧策略的动作概率比\cite{ppo}。')],
    'methods.tex':[
      ('资产筛选回答“选哪些”，类别配置回答“各占多少”。','筛选模型确定股票和国债的入选名单，类别配置模型给出各类资产的建议权重。'),
      ('沿用15期指数平滑与原定入选缓冲','采用15期指数平滑和入选缓冲规则'),
      ('八项数值因子及缺失信息见表','八项数值因子及其定义见表'),
      ('PPO方案沿用入选券等权的原有规则。','PPO方案对当期入选国债等权配置。'),
      ('概率加权避免了只选择单个状态所造成的仓位跳跃；当市场状态不确定时，配置建议处于多个预设仓位之间。','将各状态对应的预设股票权重按过滤概率加权，可减弱状态切换引起的建议权重跳变。'),
      ('市场信息描述投资环境，持仓与回撤信息说明组合当前处境。',''),
      ('交易成本通过净收益进入奖励，频繁调仓因而会影响学习到的配置关系。','交易费用计入净值，因此会影响奖励中的净值增长项。'),
      ('等权部分保留了其他市场状态的风险信息，使情景估计兼顾条件性与分散程度。','混入等权部分后，与当前市场状态相似度较低的历史情景仍有正权重。'),
      ('这样既可以查看调仓方案是否满足风险要求，也可以观察持仓后的风险变化。','')],
    'experiment.tex':[
      ('年度更换模型不重置组合价值或持仓，因而年内收益仍承接上一阶段的投资状态。','年度模型切换时，净值和已有持仓连续记录。新模型首次执行前，已有持仓的收益仍计入当年回测。'),
      (r'表\ref{tab:comparison}保留国债持仓规则的差别，因此后续结果解释为完整配置方案的比较。','两种方案对落选国债的处理不同，回测结果反映两套配置规则下的整体表现。'),
      ('全期666个观察对应33.3个日样本的权重','全期666个交易日中，损失最大的33个交易日全部计入，损失排第34的交易日按0.3的权重计入'),
      ('入选等权，沿用原持仓规则','当期入选国债等权')],
    'results.tex':[
      ('PPO-CVaR通过四类资产分散，进一步减小了波动。',r'PPO-CVaR的年化波动率为9.53\%，低于另外两种方案。'),
      ('最大回撤衡量连续下跌的累积影响','最大回撤衡量净值从此前峰值到后续低点的最大跌幅'),
      ('两种方案收益接近，但PPO的波动、尾部损失和回撤更小，体现了分散配置对收益路径的影响。',r'两种方案的累计收益接近，PPO-CVaR的波动、实现日CVaR$_{0.95}$和最大回撤幅度均较低。'),
      ('PPO的实现日CVaR95仍低于两组参照，但同期夏普不再居于首位。分年结果表明，多资产配置的风险抑制在不同市场阶段均有体现，而收益效率取决于各类资产在该阶段的回报。',r'PPO-CVaR在三个分年区间的实现日CVaR$_{0.95}$均为最低。其夏普比率在2024年和2025年居首，2026年前九个月排第三。'),
      (r'图\ref{fig:monthly}同时展示各月收益幅度，以补充月胜率只区分正负的不足。',r'各月的收益幅度见图\ref{fig:monthly}。'),
      (r'其实际股票仓位在15.86\%至96.88\%之间变化，表明风险优化后仍保留了较大的权益配置调整空间。',r'HMM-CVaR的日终股票权重在15.86\%至96.88\%之间变化。'),
      ('PPO较低的尾部损失与较低股票比例、股债金分散、现金持有和CVaR约束共同相关；HMM则保留了更多股票收益。',r'本次回测中，PPO-CVaR的平均股票权重和实现日CVaR$_{0.95}$均低于另外两种方案。HMM-CVaR的年化收益高于PPO-CVaR。'),
      ('三组累计净值与回撤路径','三种方案的累计净值与回撤路径'),
      ('三组扣费后月度收益分布','三种方案扣费后的月度收益分布'),
      ('三组日终实际资产权重','三种方案的日终实际资产权重'),
      ('共同动态风险预算与三组日终持仓情景CVaR','共同动态风险预算与三种方案的日终持仓情景CVaR')],
    'conclusion.tex':[
      ('多因子选标的','多因子资产筛选'),
      ('就本次全期比较而言，PPO-CVaR在收益与风险之间取得了较好的平衡，HMM-CVaR则保留了更多股票收益。',r'本次全期回测中，PPO-CVaR的夏普比率最高，实现日CVaR$_{0.95}$最低。HMM-CVaR的年化收益高于PPO-CVaR。')],
    'table-annual.tex':[('夏普 & 日CVaR95','夏普比率 & 实现日CVaR95')],
    'table-full.tex':[
      ('CVaR及最大回撤以损失幅度的正值表示；收益已扣除每边5bp费用。三组均为666个共同交易日。',r'CVaR和最大回撤均以正的损失幅度表示。收益已扣除每边5 bp的费用。三种方案均覆盖666个共同交易日。')]
    }
    for file,pairs in changes.items():
        for old,new in pairs:change(file,old,new)
    limitation='\\subsection{研究局限}\n'+'\n\n'.join(tex(paras[i]) for i in (189,190,191))+'\n\n'
    change('conclusion.tex',r'\subsection{后续研究方向}',limitation+r'\subsection{后续研究方向}')
    # Only the terminology categories expressly requested by the Word document.
    for p in DST.glob('*.tex'):
        s=p.read_text(encoding='utf-8');old=s
        for a,b in [('A 股','A股'),('三组方案','三种方案'),('三组模型','三种方案'),
                    ('5bp','5 bp'),('CVaR95',r'CVaR$_{0.95}$'),('日终情景CVaR','日终持仓情景CVaR')]:s=s.replace(a,b)
        s=re.sub(r'实现日CVaR(?!\$_)',lambda m:r'实现日CVaR$_{0.95}$',s)
        if s!=old:p.write_text(s,encoding='utf-8');edits.append(dict(file=p.name,kind='Word术语统一'))
    # Metrics, equations and untouched material remain identical except required terminology.
    assert (SRC/'metrics.tex').read_bytes()==(DST/'metrics.tex').read_bytes()
    assert (SRC/'references.tex').read_bytes()==(DST/'references.tex').read_bytes()
    diff=[]
    for p in SRC.glob('*.tex'):
        diff.extend(difflib.unified_diff(p.read_text(encoding='utf-8').splitlines(True),
            (DST/p.name).read_text(encoding='utf-8').splitlines(True),fromfile='v1.4/'+p.name,tofile='word修改/'+p.name))
    (OUT/'source-changes.diff').write_text(''.join(diff),encoding='utf-8')
    (OUT/'edit-manifest.json').write_text(json.dumps(dict(word_sha256=sha(WORD),original_pdf_sha256=sha(PDF),
        edits=edits,scope='Word only; original 5bp data, model, metric macros and formulas retained'),ensure_ascii=False,indent=2),encoding='utf-8')
    print('Applied',len(edits),'recorded changes; source:',DST)


if __name__=='__main__':main()
