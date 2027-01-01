"""One read-only Codex allowance check. Emits no identity, account details or credentials."""
import json,shutil,subprocess,sys,signal,time

def read_limits():
    proc=subprocess.Popen([shutil.which("codex") or "codex","app-server","--stdio"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
    try:
        def send(**o):
            proc.stdin.write(json.dumps(o)+"\n")
            proc.stdin.flush()
        def result(rid):
            for line in proc.stdout:
                r=json.loads(line)
                if r.get("id")==rid:
                    if "error" in r:raise RuntimeError('unavailable')
                    return r["result"]
            raise EOFError
        send(id=1,method="initialize",params={"clientInfo":{"name":"research_quota","version":"0.1"}})
        result(1)
        send(method="initialized")
        send(id=2,method="account/rateLimits/read",params={"excludeResetCreditDetails":True})
        return result(2)
    finally:
        proc.terminate()
        try:proc.wait(2)
        except subprocess.TimeoutExpired:proc.kill();proc.wait()

def selected(response, bucket=None):
    """Reject explicit denial, unknown quota scope or ambiguous multiple buckets."""
    if not isinstance(response,dict):return {}
    if response.get('ordinaryUsageAllowed',True) is not True:return {}
    slots=response.get("rateLimitsByLimitId") or {}
    if bucket is not None:
        return slots.get(bucket,{})
    if len(slots)>1:return {}
    # Do not silently use a model-specific bucket in place of the default.
    default=response.get("rateLimits",{})
    if slots and default!=next(iter(slots.values())):return {}
    return default

def allowed(limits):
    if not isinstance(limits,dict):return False
    spend=limits.get('individualLimit')
    if spend is not None:
        if not isinstance(spend,dict):return False
        rem=spend.get('remainingPercent')
        if type(rem) not in (int,float) or not (50<rem<=100):return False
        if type(spend.get('resetsAt')) not in (int,float) or not spend['resetsAt']>time.time():return False
    if limits.get('rateLimitReachedType') or limits.get('spendControlReached'):return False
    if not limits.get('primary'):return False
    for name in ('primary','secondary'):
        w=limits.get(name)
        if w is None:continue
        if not isinstance(w,dict):return False
        used=w.get('usedPercent')
        if type(used) not in (int,float) or not (0<=used<50):return False
        if w.get('resetsAt') is not None and (type(w['resetsAt']) not in (int,float) or not w['resetsAt']>time.time()):return False
    return True

def timeout(*args):raise TimeoutError
if __name__=="__main__":
    try:
        signal.signal(signal.SIGALRM,timeout);signal.alarm(20)
        bucket=next((x.split('=',1)[1] for x in sys.argv[1:] if x.startswith('--bucket=')),None)
        data=selected(read_limits(),bucket)
        decision=allowed(data)
        print('GO' if decision else 'SKIP')
        if '--summary' in sys.argv:
            for k in ('primary','secondary'):
                if data.get(k):
                    print(k,'remaining %',100-data[k]['usedPercent'],'minutes',data[k].get('windowDurationMins'))
        sys.exit(0 if decision else 2)
    except Exception as e:
        print("SKIP_NO_DATA",type(e).__name__);sys.exit(3)
