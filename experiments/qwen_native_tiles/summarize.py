"""Summarise the frozen pilot and illustrate changes on real held-out images."""
from collections import Counter
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pilot import DATA, OUT, read, mask

def percent(v):return f"{v:.2%}"
def fixed(v):return f"{v:.4f}"

def example_figure(rows, by_method):
    whole=by_method['whole_seed']
    tile=by_method['tile_seed']
    candidates=[i for i,r in enumerate(rows) if r['bucket']=='small']
    def find(a,b):
        return [i for i in candidates if (whole[i]['hits'],tile[i]['hits'])==(a,b)]
    selections=[]
    for pair,label in [((0,1),'切片新增命中'),((1,0),'切片失去命中'),((0,0),'两种视野均未命中'),((1,1),'两种视野均命中')]:
        idxs=find(*pair)
        if idxs:
            selections.append((idxs[0],label))
        if len(selections)==2:break
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
    bold=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',24)
    n=320; spacing=14; pad=20; top=96; row_height=n+64
    img=Image.new('RGB',(pad*2+3*n+2*spacing,top+row_height*len(selections)+40),'white')
    d=ImageDraw.Draw(img)
    d.text((pad,12),'整图视野与原图切片的网格定位',font=bold,fill='#123C42')
    d.text((pad,53),'左图为事后标注（品红框），中、右图用青色标出 Qwen 判断有缺陷的格。',font=font,fill='#38545A')
    for j,(idx,why) in enumerate(selections):
        r=rows[idx]
        source=Image.open(DATA/r['image']).convert('RGB').resize((n,n),Image.Resampling.BILINEAR)
        y=top+row_height*j
        for col,title in enumerate([why+' / '+r['category'],'整图视野（四次等预算）','原图切片（四次等预算）']):
            x=pad+col*(n+spacing)
            d.text((x,y),title,font=font,fill='#123C42')
            sub=source.copy().convert('RGBA')
            annotation=Image.new('RGBA',(n,n));pen=ImageDraw.Draw(annotation)
            if col==0:
                from scipy.ndimage import label,find_objects
                parts,_=label(mask(r),structure=np.ones((3,3),dtype=np.uint8))
                for sl in find_objects(parts):
                    if sl is None:continue
                    sy,sx=sl
                    box=(max(0,int(n*sx.start/448)-3),max(0,int(n*sy.start/448)-3),
                         min(n-1,int(n*sx.stop/448)+3),min(n-1,int(n*sy.stop/448)+3))
                    pen.rectangle(box,outline='#FF148A',width=3)
            else:
                g=(whole if col==1 else tile)[idx]['grid']
                for a,row in enumerate(g):
                    for b,val in enumerate(row):
                        if val=='D':
                            t=n//8
                            pen.rectangle((b*t,a*t,(b+1)*t-1,(a+1)*t-1),fill=(0,195,190,78),outline='#00EBCA',width=2)
            img.paste(Image.alpha_composite(sub,annotation).convert('RGB'),(x,y+33))
        d.text((pad,y+n+35),r['uid']+'    标注面积 '+str(r['area'])+' / 200,704 像素',font=font,fill='#38545A')
    img.save(OUT/'localization_examples.png')

def main():
    rows=[r for r in read(OUT/'manifest.json') if r['split']=='test']
    gate=read(OUT/'gate.json')
    s=read(OUT/'test_summary.json')
    items=read(OUT/'test_per_image.json')
    for method,values in items.items():
        assert [r['uid'] for r in values]==[r['uid'] for r in rows]
    example_figure(rows,items)
    methods={'whole_seed':'整图视野，初版规则','tile_seed':'原图四切片，初版规则','tile_selected':'原图四切片，验证选定规则'}
    out=['# 全图切片与 SkillOpt 小试结果','',
         '最终评估共 18 张图，六类各 2 张小缺陷图、1 张正常图，参考种子 42。下表只报告这批留出样本。','',
         '## Qwen 是否找到了缺陷所在的位置？','',
         '| Qwen 视野与规则 | 小缺陷图命中 | 缺陷格召回率 | 真实缺陷像素落入 D 格 | 网格 F1 | 正常图有误报 | U 格数 / 1152 |',
         '|---|---:|---:|---:|---:|---:|---:|']
    for name,label in methods.items():
        v=s[name]
        out.append(f"| {label} | {v['small_images_hit']} / 12 | {percent(v['cells']['recall'])} | {percent(v['coarse_pixels']['recall'])} | {fixed(v['cells']['dice'])} | {v['abnormal_calls_on_normals']} / 6 | {v['uncertain_cells']} |")
    pair=Counter((a['hits'],b['hits']) for a,b in zip(items['whole_seed'],items['tile_seed']) if a['bucket']=='small')
    out.extend(['',f"按同一张小缺陷图配对，切片新增命中 {pair[0,1]} 张、失去命中 {pair[1,0]} 张、两种均命中 {pair[1,1]} 张、两种均未命中 {pair[0,0]} 张。命中必须和标注在同一格。",'',
                '![同一张测试图的原图标注、整图预测与切片预测](localization_examples.png)','',
                '图中优先各展示一个新增命中和失去命中的例子（若该类型不存在则展示两种均未命中或均命中的例子）。示例中的框和预测均为离线叠加，视觉模型输入不含真值。','',
                '## 按原 DINO 像素灰区写回后','',
                '| 方法 | 像素 Dice | 缺陷像素召回率 | 正常像素误报率 |','|---|---:|---:|---:|'])
    for name,label in {'DINO':'DINO 原判','prior_one_window':'旧版灰区最密单窗，归档预测',**methods}.items():
        v=s[name]['pixels']
        out.append(f"| {label} | {fixed(v['dice'])} | {percent(v['recall'])} | {percent(v['fpr'])} |")
    count=sum(r['review_pixel'] for r in rows)
    trace=s['tile_seed']['writeback']
    out.extend(['',f"切片的 D 格覆盖了 {trace['d_true']} 个真实缺陷像素，其中仅 {trace['d_true_eligible']} 个落在可写回灰区。灰区共含 {trace['true_eligible']} 个真实缺陷像素。相对 DINO，切片复核找回 {trace['recovered']} 个原先漏检的像素，同时把 {trace['lost']} 个原本检出的缺陷像素改判为正常。"])
    out.extend(['',f'旧版在这 18 张图中有 {count} 张触发局部复核。新方案全图覆盖，每种实际运行的规则、视野组合均为 18 × 4 = 72 次测试调用。整图视野对照也对四个象限分别作答。','',
                '## 一次 SkillOpt 更新','',
                f"官方反思模块用校园 qwen-plus 从 8 张训练图的轨迹生成候选；验证分数由 {gate['base']:.4f} 变为 {gate['candidate']:.4f}。门控决定为 `{gate['action']}`。"])
    if gate['action']=='reject':
        out.append('候选在选择集没有取得严格提升，最终评估沿用初版规则。两条切片成绩相同，来自同一批回包。')
    else:
        out.append('候选通过选择集门槛后冻结。选定规则重新在留出的 18 张图上独立调用，与初版切片的视野、参考和网格相同。')
    files=list((OUT/'calls').rglob('q*.json'))
    tokens=sum(read(p)['usage']['total_tokens'] for p in files)
    opt=read(OUT/'reflection.json')['optimizer_usage']['_total']
    out.extend(['','- [初版规则](../initial_skill.md)、[候选规则](candidate_skill.md)、[入选规则](best_skill.md)、[验证逐图分数](gate.json)。',
                f"- 纳入计分并去重的视觉回复为 {len(files)} 份，{tokens:,} token；另有 {opt['calls']} 份成功文本反思回复，{opt['total_tokens']:,} token。用量不含重试。一份网格回复在字母间插入空格，解析时对所有回复统一忽略空白后再校验 4×4 个 D/N/U 字母。",
                '- 小缺陷图和正常图按预设比例抽样，12 个小缺陷实例不足以推断整套六类数据的泛化效果。输出定位网格为 8×8，像素边界主要依赖 DINO 原热图。',
                '- 六类原方案用三个参考种子做类别宏平均，本次只用种子 42，表内像素和网格计数按样本池汇总。',
                '- [逐图明细](test_per_image.json)、[计数与分母](test_summary.json)、[取样与方法](../README.md)。',''])
    (OUT/'结果.md').write_text('\n'.join(out),encoding='utf8')
    print('\n'.join(out[:11]))
if __name__=='__main__':
    main()

