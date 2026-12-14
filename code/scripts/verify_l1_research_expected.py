import csv, json, math, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def rows(task, name):
    with open(os.path.join(ROOT, "tasks", task, "initial", "data", name), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def pearson(xs, ys):
    n = len(xs)
    mx = sum(xs)/n; my = sum(ys)/n
    num = sum((x-mx)*(y-my) for x,y in zip(xs,ys))
    dx = math.sqrt(sum((x-mx)**2 for x in xs)); dy = math.sqrt(sum((y-my)**2 for y in ys))
    return num/(dx*dy)

iris = rows("l1-iris-001", "iris.csv")
species = ["setosa","versicolor","virginica"]
out = {"dataset":{"rows":len(iris),"species_counts":{s:sum(1 for r in iris if r["species"]==s) for s in species}},"means_cm":{},"correlations":{}}
for s in species:
    rs=[r for r in iris if r["species"]==s]
    out["means_cm"][s]={k:round(sum(float(r[k]) for r in rs)/len(rs),2) for k in ["sepal_length","sepal_width","petal_length","petal_width"]}
out["correlations"]["sepal_length_petal_length"]=round(pearson([float(r["sepal_length"]) for r in iris],[float(r["petal_length"]) for r in iris]),3)
out["correlations"]["petal_length_petal_width"]=round(pearson([float(r["petal_length"]) for r in iris],[float(r["petal_width"]) for r in iris]),3)
print("IRIS", json.dumps(out, ensure_ascii=False, indent=1))

gap = rows("l1-gapminder-001", "gapminder.csv")
years=sorted({int(r["year"]) for r in gap}); conts=sorted({r["continent"] for r in gap})
gout={"dataset":{"rows":len(gap),"countries":len({r["country"] for r in gap}),"years":years,"continents":conts},"life_expectancy_2007":{},"life_expectancy_change":{},"log_gdp_life_exp_correlation_2007":None}
for c in conts:
    a=[float(r["lifeExp"]) for r in gap if r["continent"]==c and int(r["year"])==1952]
    b=[float(r["lifeExp"]) for r in gap if r["continent"]==c and int(r["year"])==2007]
    gout["life_expectancy_2007"][c]=round(sum(b)/len(b),2)
    gout["life_expectancy_change"][c]=round(sum(b)/len(b)-sum(a)/len(a),2)
r07=[r for r in gap if int(r["year"])==2007]
gout["log_gdp_life_exp_correlation_2007"]=round(pearson([math.log10(float(r["gdpPercap"])) for r in r07],[float(r["lifeExp"]) for r in r07]),3)
print("GAP", json.dumps(gout, ensure_ascii=False, indent=1))

wine = rows("l1-wine-001", "wine.csv")
classes=sorted({r["class"] for r in wine})
wout={"dataset":{"rows":len(wine),"class_counts":{c:sum(1 for r in wine if r["class"]==c) for c in classes}},"means":{},"contrast":{}}
for c in classes:
    rs=[r for r in wine if r["class"]==c]
    wout["means"][c]={k:round(sum(float(r[k]) for r in rs)/len(rs),2) for k in ["alcohol","flavanoids","color_intensity"]}
wout["contrast"]["flavanoids_class3_minus_class1"]=round(wout["means"]["3"]["flavanoids"]-wout["means"]["1"]["flavanoids"],2)
wout["contrast"]["color_intensity_class3_minus_class1"]=round(wout["means"]["3"]["color_intensity"]-wout["means"]["1"]["color_intensity"],2)
print("WINE", json.dumps(wout, ensure_ascii=False, indent=1))