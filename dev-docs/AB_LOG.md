
## A/B 1250

| name | client | L-1 | L101 | L103 | L104 | moe_topk | trace |
|---|---|---|---|---|---|---|---|
| nofuseq | 15.42502 | 0.0 | 0.0 | 0.2959 | 0.0 | topk rows=51 id_diff=508 w_maxdiff=3.800e-01 ❌ | M=51 topk=10 E=512 N=640 w1=(512, 640, 1280)/torch.uint8 w2=(512, 2560, 160)/torch.uint8 block=(0, 32) fp8w8a8=False int8w8a8=False int4w4a16=True act=silu gate |
| noalignjit | 14.0016 | 0.0 | 0.0 | 0.2959 | 0.0 | topk rows=51 id_diff=508 w_maxdiff=3.135e-01 ❌ | M=51 topk=10 E=512 N=640 w1=(512, 640, 1280)/torch.uint8 w2=(512, 2560, 160)/torch.uint8 block=(0, 32) fp8w8a8=False int8w8a8=False int4w4a16=True act=silu gate |
| nosumred | 18.02765 | 0.0 | 0.0 | 0.2959 | 0.0 | topk rows=51 id_diff=510 w_maxdiff=3.485e-01 ❌ | M=51 topk=10 E=512 N=640 w1=(512, 640, 1280)/torch.uint8 w2=(512, 2560, 160)/torch.uint8 block=(0, 32) fp8w8a8=False int8w8a8=False int4w4a16=True act=silu gate |

## A/B 1300

| name | client | L-1 | L101 | L103 | L104 | moe_topk | trace |
|---|---|---|---|---|---|---|---|
| base | 13.44909 | 0.0 | 0.0 | 0.2959 | 0.0 | topk rows=51 id_diff=510 w_maxdiff=3.658e-01 ❌ | M=51 topk=10 E=512 N=640 w1=(512, 640, 1280)/torch.uint8 w2=(512, 2560, 160)/torch.uint8 block=(0, 32) fp8w8a8=False int8w8a8=False int4w4a16=True act=silu gate |

## A/B 1310

| name | client | L-1 | L101 | L103 | L104 | moe_topk | trace |
|---|---|---|---|---|---|---|---|
| base | 11.05582 | 0.0 | 0.0 | 0.2959 | 0.0 | L01 rows=51 id_diff=411 w_maxdiff=2.597e-01 ❌ | M=51 topk=10 E=512 N=640 w1=(512, 640, 1280)/torch.uint8 w2=(512, 2560, 160)/torch.uint8 block=(0, 32) fp8w8a8=False int8w8a8=False int4w4a16=True act=silu gate |

## A/B 1320

| name | client | L-1 | L101 | L103 | L104 | moe_topk | trace |
|---|---|---|---|---|---|---|---|
| cfg16 | 6.835234 | 0.0 | 0.0 | 0.0 | 0.0 | L01 rows=51 id_diff=52 w_maxdiff=2.171e-02 ❌ | M=51 topk=10 E=512 N=640 w1=(512, 640, 1280)/torch.uint8 w2=(512, 2560, 160)/torch.uint8 block=(0, 32) fp8w8a8=False int8w8a8=False int4w4a16=True act=silu gate |
| cfg32 | 9.176851 | 0.0 | 0.0 | 0.07666 | 0.0 | L01 rows=51 id_diff=315 w_maxdiff=6.646e-02 ❌ | M=51 topk=10 E=512 N=640 w1=(512, 640, 1280)/torch.uint8 w2=(512, 2560, 160)/torch.uint8 block=(0, 32) fp8w8a8=False int8w8a8=False int4w4a16=True act=silu gate |
| cfg64 | 5.816106 | 0.0 | 0.0 | 0.1016 | 0.0 | L01 rows=51 id_diff=279 w_maxdiff=4.202e-02 ❌ | M=51 topk=10 E=512 N=640 w1=(512, 640, 1280)/torch.uint8 w2=(512, 2560, 160)/torch.uint8 block=(0, 32) fp8w8a8=False int8w8a8=False int4w4a16=True act=silu gate |

## A/B 1330

| name | client | L-1 | L101 | L103 | L104 | moe_topk | trace |
|---|---|---|---|---|---|---|---|
| cfg16 | 6.835234 | 0.0 |  |  |  | L01 rows=51 id_diff=52 w_maxdiff=2.171e-02 ❌ | M=51 topk=10 E=512 N=640 w1=(512, 640, 1280)/torch.uint8 w2=(512, 2560, 160)/torch.uint8 block=(0, 32) fp8w8a8=False int8w8a8=False int4w4a16=True act=silu gate |
| cfg128 | 8.554464 | 0.0 |  |  |  | L01 rows=51 id_diff=287 w_maxdiff=7.626e-02 ❌ | M=51 topk=10 E=512 N=640 w1=(512, 640, 1280)/torch.uint8 w2=(512, 2560, 160)/torch.uint8 block=(0, 32) fp8w8a8=False int8w8a8=False int4w4a16=True act=silu gate |
| cfg32n | 5.937124 | 0.0 |  |  |  | L01 rows=51 id_diff=319 w_maxdiff=6.345e-02 ❌ | M=51 topk=10 E=512 N=640 w1=(512, 640, 1280)/torch.uint8 w2=(512, 2560, 160)/torch.uint8 block=(0, 32) fp8w8a8=False int8w8a8=False int4w4a16=True act=silu gate |
| cfg16b | 6.835234 | 0.0 |  |  |  | L01 rows=51 id_diff=52 w_maxdiff=2.171e-02 ❌ | M=51 topk=10 E=512 N=640 w1=(512, 640, 1280)/torch.uint8 w2=(512, 2560, 160)/torch.uint8 block=(0, 32) fp8w8a8=False int8w8a8=False int4w4a16=True act=silu gate |

## A/B 1340

| name | client | L-1 | L101 | L103 | L104 | moe_topk | trace |
|---|---|---|---|---|---|---|---|
| c16_noggn | 7.426183 | 0.0 |  |  |  | L01 rows=51 id_diff=62 w_maxdiff=2.324e-02 ❌ | M=51 topk=10 E=512 N=640 w1=(512, 640, 1280)/torch.uint8 w2=(512, 2560, 160)/torch.uint8 block=(0, 32) fp8w8a8=False int8w8a8=False int4w4a16=True act=silu gate |
| c16_nohc | 9.353026 | 0.0 |  |  |  | L01 rows=51 id_diff=63 w_maxdiff=1.880e-02 ❌ | M=51 topk=10 E=512 N=640 w1=(512, 640, 1280)/torch.uint8 w2=(512, 2560, 160)/torch.uint8 block=(0, 32) fp8w8a8=False int8w8a8=False int4w4a16=True act=silu gate |
| c16_noall | 8.010488 | 0.0 |  |  |  | L01 rows=51 id_diff=63 w_maxdiff=2.043e-02 ❌ | M=51 topk=10 E=512 N=640 w1=(512, 640, 1280)/torch.uint8 w2=(512, 2560, 160)/torch.uint8 block=(0, 32) fp8w8a8=False int8w8a8=False int4w4a16=True act=silu gate |

## A/B 1350

| name | client | L-1 | L101 | L103 | L104 | moe_topk | trace |
|---|---|---|---|---|---|---|---|
| cfg16 | 6.835234 | 0.0 |  |  |  | L01 rows=51 id_diff=52 w_maxdiff=2.171e-02 ❌ | M=51 topk=10 E=512 N=640 w1=(512, 640, 1280)/torch.uint8 w2=(512, 2560, 160)/torch.uint8 block=(0, 32) fp8w8a8=False int8w8a8=False int4w4a16=True act=silu gate |

## A/B 1360

| name | client | L-1 | L101 | L103 | L104 | moe_topk | trace |
|---|---|---|---|---|---|---|---|
| cfg16 | 6.835234 |  |  |  |  | L01 rows=51 id_diff=52 w_maxdiff=2.171e-02 ❌ | M=51 topk=10 E=512 N=640 w1=(512, 640, 1280)/torch.uint8 w2=(512, 2560, 160)/torch.uint8 block=(0, 32) fp8w8a8=False int8w8a8=False int4w4a16=True act=silu gate |

## A/B 1370

| name | client | L-1 | L101 | L103 | L104 | moe_topk | trace |
|---|---|---|---|---|---|---|---|
| cfg16 | 6.835234 |  |  |  |  | L01 rows=51 id_diff=52 w_maxdiff=2.171e-02 ❌ | M=51 topk=10 E=512 N=640 w1=(512, 640, 1280)/torch.uint8 w2=(512, 2560, 160)/torch.uint8 block=(0, 32) fp8w8a8=False int8w8a8=False int4w4a16=True act=silu gate |

## A/B 1400

| name | client | L-1 | L101 | L103 | L104 | moe_topk | trace |
|---|---|---|---|---|---|---|---|
| c16_hcmixoff | 6.835234 |  |  |  |  | L01 rows=51 id_diff=52 w_maxdiff=2.171e-02 ❌ | M=51 topk=10 E=512 N=640 w1=(512, 640, 1280)/torch.uint8 w2=(512, 2560, 160)/torch.uint8 block=(0, 32) fp8w8a8=False int8w8a8=False int4w4a16=True act=silu gate |
| c16_hcfoldoff | 6.835234 |  |  |  |  | L01 rows=51 id_diff=52 w_maxdiff=2.171e-02 ❌ | M=51 topk=10 E=512 N=640 w1=(512, 640, 1280)/torch.uint8 w2=(512, 2560, 160)/torch.uint8 block=(0, 32) fp8w8a8=False int8w8a8=False int4w4a16=True act=silu gate |
| c16_hcfusoff | 6.835234 |  |  |  |  | L01 rows=51 id_diff=52 w_maxdiff=2.171e-02 ❌ | M=51 topk=10 E=512 N=640 w1=(512, 640, 1280)/torch.uint8 w2=(512, 2560, 160)/torch.uint8 block=(0, 32) fp8w8a8=False int8w8a8=False int4w4a16=True act=silu gate |

## A/B 1410

| name | client | L-1 | L101 | L103 | L104 | moe_topk | trace |
|---|---|---|---|---|---|---|---|
| c16_ggntorch | 8.224237 |  |  |  |  | L01 rows=51 id_diff=52 w_maxdiff=2.171e-02 ❌ | M=51 topk=10 E=512 N=640 w1=(512, 640, 1280)/torch.uint8 w2=(512, 2560, 160)/torch.uint8 block=(0, 32) fp8w8a8=False int8w8a8=False int4w4a16=True act=silu gate |

## A/B 1500

| name | client | L-1 | L101 | L103 | L104 | moe_topk | trace |
|---|---|---|---|---|---|---|---|
| c16_nosc |  |  |  |  |  |  |  |
| c16_sc1 |  |  |  |  |  |  |  |
