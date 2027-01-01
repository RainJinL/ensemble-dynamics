"""Generate an offline, mobile-friendly research note from frozen experiment outputs."""
import json
from pathlib import Path
import numpy as np
from local_law import marginal
from experiment import D, SEEDS

a,b,c=[json.loads((D/(i+'.json')).read_text()) for i in ('summary','evidence','local')]
sens=json.loads((D/'mlp_sensitivity.json').read_text())
theta=json.loads((D/'fit_41.json').read_text())['synthetic']['joint']
raw=np.load(D/'local.npz')
def tuned(name,window):
    return np.mean([r['acc'] for r in sens if r['task']==name and r['window']==window])
def stat(task,k):
    return a[task]['values'][k]['acc']
def bar(key,num,color='var(--teal)'):
    return f'<div class="bar"><span>{key}</span><div><i style="width:{num*100:.5f}%;background:{color}"></i></div><b>{num:.2%}</b></div>'
def digits():
    ds=[np.load(D/f'digits_{s}.npz') for s in SEEDS]
    base=np.mean([((d['y']<0)&(d['x']==0)).sum(1)/(d['x']==0).sum(1) for d in ds])
    def grid(v,cap):
        return '<figure><div class="matrix">'+''.join(f'<i class="c{int(j)}"></i>' for j in v)+'</div><figcaption>'+cap+'</figcaption></figure>'
    d=ds[0];x,y=d['x'][0],d['y'][0]
    def fill(k):
        return np.where(x==0,np.where(d[k][0]<-1e-12,-1,1),x)
    return (bar('二维 MLP',tuned('digits','2d'),'var(--slate)')+bar('全猜背景',base,'#9b8b73')+bar('隐关系链',stat('digits','joint'),'var(--red)'),
            grid(y,'真实图像')+grid(x,'损坏观测')+grid(fill('joint'),'隐关系链')+grid(fill('mlp2d'),'二维 MLP'))
def card(task,idx):
    x=raw[task+'_41_x'][idx];l=raw[task+'_41_law'][idx]
    m,r,w=marginal(theta,x[None,:]);r,w=r[0],w[0]
    np.testing.assert_allclose(r,raw[task+'_41_reset'][idx],atol=1e-7)
    edges=list(np.flatnonzero(np.diff(l))+1);guess=int(np.argmax(r))+1
    colors=['#067b6c','#d78136','#a6b0bd']
    rects=''.join(f'<rect x="{5*i}" width="5.05" height="13" fill="{colors[j]}"/>' for i,j in enumerate(l))
    x0=np.arange(128)*5+2.5
    def path(v):
        return ' '.join(f'{u},{136-108*q:.2f}' for u,q in zip(x0,v))
    regions=''; lo=np.zeros(128)
    for k,color in enumerate(colors):
        hi=lo+w[:,k]
        regions+=f'<polygon fill="{color}" points="{path(lo)} {" ".join(path(hi).split()[::-1])}"/>'
        lo=hi
    mark=''.join(f'<line x1="{5*i}" x2="{5*i}" y1="0" y2="137" stroke="#142835" stroke-width="2" stroke-dasharray="4 3"/>' for i in edges)
    mark+=f'<path d="M {guess*5} 20 V 143" stroke="#c73833" stroke-width="2.6"/><path d="M {guess*5-6} 143 h 12 l -6 -9 Z" fill="#c73833"/>'
    caption='、'.join(str(i) for i in edges) if edges else '无分界'
    return f'''<div class="plot"><div class="legend"><span>真实规律</span><span>上方色带</span></div>
    <svg role="img" aria-label="真实分区和逐点推断的规律后验" viewBox="0 0 640 145">{rects}{regions}{mark}</svg>
    <div class="axis"><span>1</span><span>32</span><span>64</span><span>96</span><span>128</span></div>
    <div class="legend line"><span>实际分界　<b>{caption}</b></span><span class="red">重置概率最高　<b>{guess}</b> 格后 · {r.max():.1%}</span></div></div>'''
def panels():
    rows=[('switch','单次变化'),('twice','两次变化'),('pair_switch','相似规律'),('steady','全程稳定')]
    labels='';graphs='';controls=''
    for i,(tag,label) in enumerate(rows):
        controls+=f'<input type="radio" name="ex" id="r{i}" {"checked" if not i else ""}>'
        labels+=f'<label for="r{i}">{label}</label>'
        graphs+=f'<div class="p{i}">{card(tag,0)}</div>'
    return controls+'<div class="switch">'+labels+'</div><div class="panels">'+graphs+'</div>'
def table():
    cols=['local','global','tile32','tile64']
    s=''
    for t,name in [('switch','结构与独立区'),('pair_switch','二点相同的两类'),('steady','全程稳定'),('rapid','关系快速翻转'),('twice','两次变化')]:
        vals=[c[t]['metrics'][k]['nll'] for k in cols]
        s+='<tr><th>'+name+'</th>'+''.join(f'<td class="{"best" if v==min(vals) else ""}">{v:.4f}</td>' for v in vals)+'</tr>'
    return s
dig,grid=digits()
main=''.join([bar('隐关系链',stat('nominal','joint')),bar('二点匹配',stat('nominal','pair'),'#b07941'),bar('一维 MLP',tuned('nominal','1d'),'var(--slate)'),bar('普通链',stat('nominal','chain'),'#9b8b73')])
doc="""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>系综智能 · 实验札记 01</title><style>
:root{--ink:#172e3b;--teal:#067b6c;--slate:#44617e;--red:#b14433;--paper:#f6f5f0;--muted:#556572;--rule:#d4d9d4}
*{box-sizing:border-box}html{font-size:16px}body{margin:0;color:var(--ink);background:var(--paper);font:1rem/1.76 system-ui,"PingFang SC","Microsoft Yahei",sans-serif;font-variant-numeric:tabular-nums}main,header>div{max-width:970px;margin:auto;padding:0 40px}header{background:#102e36;color:#f8f6e8;border-top:6px solid #6ac2a5;padding:30px 0 40px}.meta,.legend,.axis,.line,.chips{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}.meta,small,.eyebrow,.axis{font:600 .76rem/1.6 ui-monospace,Consolas,monospace;letter-spacing:.07em}.meta{color:#a7dacf;border-bottom:1px solid #416069;padding-bottom:15px}h1,h2,h3,p{margin:0}h1{font-size:clamp(2rem,4vw,3.1rem);letter-spacing:-.03em;line-height:1.26;margin:30px 0 15px}h1 span{display:block;color:#9bdac4;font-size:.55em;letter-spacing:0;margin-top:8px;font-weight:450}header p{max-width:730px;color:#e3efed;font-size:1.08rem}h2{font-size:1.65rem;line-height:1.35;letter-spacing:-.025em;margin:8px 0 14px}h3{font-size:1rem;margin-bottom:12px}section{padding:35px 0;border-bottom:1px solid var(--rule)}p+p{margin-top:12px}.eyebrow,.green,a{color:var(--teal)}.red{color:var(--red)}.sheet{padding:22px;border:1px solid var(--rule);background:#fff;margin-top:18px;border-radius:12px;min-width:0}.duo{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:15px}.bar{display:grid;grid-template-columns:5em 1fr 4.3em;gap:.45em;align-items:center;font-size:.88rem;margin:10px 0}.bar>div{background:#e8edeb;border-radius:3px}.bar i{display:block;height:11px;border-radius:3px}.bar b{text-align:right}.muted,figcaption,footer,.legend{color:var(--muted);font-size:.865rem}.muted{margin-top:14px}.formula{font:1.15rem/1.6 Georgia,serif;padding:14px 18px;background:#dfece7;margin:15px 0;color:#125548;border-left:3px solid var(--teal)}.chips{justify-content:flex-start;gap:12px;font-size:.86rem;margin:17px 0}.chips i{display:inline-block;width:10px;height:10px;margin-right:5px;border-radius:2px}.axis{color:#657482;font-weight:400}.line{padding-top:10px;border-top:1px solid var(--rule);margin-top:10px}.panels>div{display:none}svg{display:block;width:100%;margin-top:8px}.switch{display:flex;gap:6px;flex-wrap:wrap;margin-bottom:18px}.switch label{cursor:pointer;background:#edf1ef;border-radius:7px;padding:7px 12px;font-size:.85rem;font-weight:600}.switch label:hover{background:#d7e8e4}input{position:absolute;opacity:0;width:1px;height:1px}
""" + '\n'.join(f'#r{i}:checked~.panels .p{i}{{display:block}}#r{i}:checked~.switch label[for=r{i}]{{background:var(--ink);color:white}}#r{i}:focus-visible~.switch label[for=r{i}]{{outline:3px solid #dc8f48}}' for i in range(4)) + """
.pixels{display:flex;gap:14px;max-width:550px;margin:9px auto}figure{margin:0;flex:1;text-align:center}.matrix{display:grid;grid-template-columns:repeat(8,1fr);gap:1px;background:#e6e9e6;border:1px solid #d5dad6}.matrix i{aspect-ratio:1}.c1{background:#1d3745}.c-1{background:#fff}.c0{background:#eeb883}figcaption{margin-top:6px}.wrap{overflow-x:auto;margin-top:16px}table{border-collapse:collapse;font-size:.92rem;width:100%}td,th{white-space:nowrap;padding:11px 9px;border-bottom:1px solid var(--rule);text-align:right}th:first-child{text-align:left;font-weight:500}thead{background:#e5ebe7;font-size:.8rem}td.best{color:#026755;font-weight:700;background:#e7f2eb}summary{cursor:pointer;color:var(--teal);font-weight:600}details{margin-top:15px}details p{font-size:.92rem;padding-top:7px}footer{padding:26px 0 50px}a{text-underline-offset:3px}
@media(max-width:740px){main,header>div{padding:0 19px}.duo{grid-template-columns:1fr;gap:0}header{padding:23px 0 28px}.sheet{padding:15px}.meta{font-size:.69rem}h2{font-size:1.38rem}section{padding:27px 0}.switch label{padding:7px 9px;font-size:.78rem}.switch{display:grid;grid-template-columns:repeat(2,1fr);text-align:center}.pixels{gap:7px}figcaption{font-size:.72rem}.chips{gap:8px;font-size:.77rem}td,th{padding:9px 5px}table{font-size:.79rem}thead{font-size:.74rem}}
@media print{body{background:white}header{color:var(--ink);background:white}header p,h1 span,.meta{color:var(--ink)}.sheet,table,figure{break-inside:avoid}*{print-color-adjust:exact}summary{display:none}details>*{display:block}}
</style></head><body><header><div><div class="meta"><span>ENSEMBLE DYNAMICS　/　01</span><span>2027.01.01　 v0.1.0</span></div>
<h1>系综智能<span>如果规律本身也会变，模型怎么判断？</span></h1>
<p>三轮实验把缺失的符号、支配它们的局部规律和规律的分界一起纳入推断。目前最清楚的收益是少给错误答案过高的概率。换成真实图像，最初的一维模型明显落后。</p></div></header>
<main><section><div class="eyebrow">01　/　物理起点</div><h2>把相互作用也当作未知量</h2><p>一段序列里，前半可能偏好相邻符号相同，后半可能偏好相反。观测本身还会出错。我们不预先指定每一格遵循哪条规律，让所有可能的解释按玻尔兹曼权重参与投票。</p>
<div class="formula">−H = h ∑ xᵢsᵢ + J ∑ gᵢsᵢsᵢ₊₁ + K ∑ gᵢgᵢ₊₁</div>
<p>待恢复的符号是 <b>s</b>，观测是 <b>x</b>，局部规律是 <b>g</b>。训练只拟合三个系数，分别控制对观测的信任、对邻近规律的遵从程度，以及规律维持多久。温度固定为 1。</p>
<details><summary>为什么专门设计一个二点相关完全相同的对照？</summary><p>只看两点，隔位相连的奇偶链可以精确模仿隐关系模型。两个生成器连续四点的期望却分别约为 0.543 和 0.685。若结果只依靠二点统计，两者很难拉开差距。实际测试中，换到奇偶链生成的数据，隐关系模型从领先变为落后，说明高阶结构的作用取决于数据。</p></details></section>
<section><div class="eyebrow">02　/　ED-001</div><h2>同一套模型，在两个世界里表现相反</h2><p>隐藏 45% 的位置，另外把可见符号以 10% 概率翻转。只在缺失格记分。下图使用验证集选择训练轮数后的神经网络作为更强对照，条长表示准确率，满格为 100%。</p>
<div class="duo"><div class="sheet"><h3>合成序列　·　慢变规律</h3>@@main@@<p class="muted">生成器刻意匹配模型。三次训练，每次用 384 条序列，主测试共 1,536 条。</p></div>
<div class="sheet"><h3>真实图像　·　手写数字补全</h3>@@dig@@<p class="muted">在图像上重新训练。按行展开的一维链遗漏了上下邻域，且背景像素多。没有做数字分类。</p></div></div>
<div class="sheet"><div class="pixels">@@grid@@</div><p class="muted">固定取种子 41 的第 1 张测试图。橙色为缺失格，深色为笔画。填补时可见格保持原样，包含翻转噪声。此处二维 MLP 使用原方案的 55 轮版本。</p></div>
<details><summary>神经网络的训练轮数对结论有多大影响？</summary><p>初始 55 轮方案都达到上限。后续用整条序列留出 64 条，在 1 至 150 轮间选择，再用全部 384 条重训。合成任务的 MLP 由 77.17% 提高至 78.16%，二维图像 MLP 从 77.17% 提高至 77.45%。跨种子的测试图可能重复。模型参数量及运算量没有对齐。</p></details></section>
<section><div class="eyebrow">03　/　ED-002</div><h2>有多种解释时，根据证据调整信心</h2><p>三类候选分别是隐关系链、二点匹配链和独立符号。先对各自的配分函数做归一化，再用观测更新候选权重。打分采用负对数概率（NLL），越小越好。猜错时信心越高，扣分越多。</p>
<div class="wrap"><table><thead><tr><th>序列长度</th><th>等权</th><th>只选最可能</th><th>证据加权</th><th>准确率变化</th></tr></thead><tbody>@@evid@@</tbody></table></div>
<p class="muted">每个长度 4,608 条，三类等频。三个候选包含真实生成机制。长度 128 时，相对等权的 NLL 降幅为 0.0513，97.5% 配对区间为 0.0495 至 0.0531。若前后两段规律不同，整条共用权重反而比等权差。</p></section>
<section><div class="eyebrow">04　/　ED-003</div><h2>规律会在什么地方改变？</h2><p>给每个位置之间的连接一个 1/64 的概率中断并重抽规律。模型对所有可能的分段求和，无需看到真实分界。下面可切换四种情况，查看同一个算法怎样分配概率。</p>
<div class="sheet">@@panels@@<div class="chips"><span><i style="background:#067b6c"></i>隐关系</span><span><i style="background:#d78136"></i>二点匹配</span><span><i style="background:#a6b0bd"></i>独立符号</span></div><p class="muted">每种情况固定展示种子 41 的第 1 条。每个位置的色块高度占比显示后验概率，总和 100%。虚线标记真实分界，红线为最可能重置的位置。即使全程稳定，最高点也会存在。重置可以抽到同一种规律。</p></div>
<div class="wrap"><table><thead><tr><th>测试情形</th><th>局部</th><th>全局</th><th>分块 32</th><th>分块 64</th></tr></thead><tbody>@@table@@</tbody></table></div><p class="muted">各条件 1,536 条新序列，长度 128。各行最小 NLL 以绿色标出。主任务中，局部法比固定 64 格少 0.0059，98.33% 配对区间为 0.0039 至 0.0079。稳定序列上比全局多 0.0084。</p>
<div class="duo"><div class="sheet"><h3>预测概率改善，答对的格数几乎不变</h3><p>结构与独立区交替时，NLL 从 0.6381 降到 0.5949。准确率仅从 65.38% 到 65.39%。</p></div><div class="sheet"><h3>找到真实分界仍然困难</h3><p>允许前后偏差 8 格，主任务命中 32.42%，只猜中点也有 21.61%。当两侧二点相关相同，局部法只命中 16.15%，低于猜中点的 19.21%。</p></div></div></section>
<section><div class="eyebrow">05　/　下一项检验</div><h2>能否只为少数区域保留更多细节？</h2><p>本轮用精确链式推断作为参照。下一轮将多个位置合成一个块，测试能否用局部涨落判断哪些边界信息值得保留。在相同计算预算下，与固定压缩、随机分配、谱截断比较，并计入选择成本。若无优势，放弃效率主张。</p>
<p><b>研究边界</b>　这些原型可用已有链式概率模型和动态规划表述。尚未证明通用架构创新，没有在语言任务或同算力 Transformer 对照上获得结果。</p>
<details open><summary>验证与复现</summary><p>小系统穷举和梯度核查已通过，单独用直接转移概率复核第二轮的 15,360 条样本。第三轮对 243 种短观测枚举 16 种切分。独立目录已复跑，属于同环境复现。区间按测试序列分层配对重抽 5,000 次，条件于现有训练结果。</p><p>配套仓库内有训练代码、逐样本记录、冻结实验协议和三轮指标。运行 <code>bash reproduce.sh</code> 可在新目录重算并对比。预设主对照、补充分析和负结果见 docs/results.md。</p></details></section>
<footer>Ensemble Dynamics · 研究记录 01　/　<a href="https://proceedings.mlr.press/v80/mensch18a.html">可微动态规划</a>　<a href="https://arxiv.org/abs/1704.06279">互信息与重整化</a><p>数字图像来自 Alpaydin 和 Kaynak（1998）的 <a href="https://doi.org/10.24432/C50P49">UCI Optical Recognition of Handwritten Digits</a>，按 <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a> 使用，已二值化、加噪并遮盖部分像素。</p></footer></main></body></html>"""
rows=''
for L in ('32','128'):
    ms=b[L]['balanced']['metrics']
    rows+=f'<tr><th>{L} 格</th>'+''.join(f'<td>{ms[k]["nll"]:.4f}</td>' for k in ('uniform','hard'))+f'<td class="best">{ms["soft"]["nll"]:.4f}</td><td>{100*(ms["soft"]["accuracy"]-ms["uniform"]["accuracy"]):+.3f} 个百分点</td></tr>'
for k,v in [('dig',dig),('grid',grid),('main',main),('panels',panels()),('table',table()),('evid',rows)]:doc=doc.replace('@@'+k+'@@',v)
assert '@@' not in doc
Path(__file__).with_name('REPORT.html').write_text(doc,encoding='utf-8')
