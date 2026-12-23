try:
    from musa_relaxed_capture import install as _install_relaxed

    _install_relaxed()
except Exception:  # 不让补丁影响正常启动
    pass
try:
    import timing as _tm
    _tm.install()
except Exception:
    pass
try:
    import zerotrace as _zt
    _zt.install()
except Exception:
    pass
try:
    import filltrace as _ft
    _ft.install()
except Exception:
    pass
try:
    import cpudet as _cd
    _cd.install()
except Exception:
    pass
try:
    import stacksampler as _ss
    _ss.install()
except Exception:
    pass
try:
    import opaudit as _oa
    _oa.install()
except Exception:
    pass
try:
    import stepwatch as _sw
    _sw.install()
except Exception:
    pass
