type Counts = [number, number, number]
type ImportScores = {tags:string[];matches:Record<"prior"|"base"|"direct"|"practice",number[]>}
export type MatchedGpu = {
  words?: {dev:Record<"base"|"public20"|"reviewed22",Counts>;checks:Record<"base"|"import44"|"import46",Counts>;trace:ImportScores;changed:{text:string;target:string;before:string;after:string}[];pairs:{gains:number;losses:number}}
  prompted?: number | Counts
  direct20?: Counts
  practice50?: Counts
  direct30?: Counts
  reviewed22?: number | Counts
  seeds?: Counts
  reviewedBase?: Counts
  delta22?: number
  vs20?: {pp:number;interval:number[]}
  trace?: ImportScores
  note?: string
}
export const matchedGpu: MatchedGpu | null = {
  "seeds": [
    17,
    29,
    43
  ],
  "prompted": [
    14,
    14,
    14
  ],
  "direct20": [
    12,
    14,
    18
  ],
  "practice50": [
    15,
    14,
    9
  ],
  "direct30": [
    23,
    16,
    15
  ],
  "vs20": {
    "pp": -3.33,
    "interval": [
      -13.33,
      6.11
    ]
  },
  "reviewed22": [
    23,
    23,
    23
  ],
  "reviewedBase": [
    14,
    14,
    14
  ],
  "delta22": 11,
  "trace": {
    "matches": {
      "prior": [
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1
      ],
      "base": [
        1,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        1,
        0,
        0,
        0,
        0,
        1
      ],
      "direct": [
        1,
        1,
        0,
        0,
        1,
        0,
        1,
        1,
        1,
        1,
        1,
        0,
        1,
        0,
        1
      ],
      "practice": [
        1,
        1,
        0,
        1,
        1,
        0,
        1,
        0,
        1,
        0,
        1,
        0,
        1,
        0,
        1
      ]
    },
    "tags": [
      "billing",
      "refund",
      "account",
      "refund",
      "refund",
      "delivery",
      "technical",
      "delivery",
      "technical",
      "billing",
      "technical",
      "account",
      "account",
      "delivery",
      "billing"
    ]
  },
  "words": {
    "dev": {
      "base": [
        20,
        20,
        20
      ],
      "public20": [
        53,
        53,
        53
      ],
      "reviewed22": [
        52,
        52,
        52
      ]
    },
    "checks": {
      "base": [
        8,
        8,
        8
      ],
      "import44": [
        14,
        14,
        14
      ],
      "import46": [
        14,
        14,
        14
      ]
    },
    "trace": {
      "tags": [
        "billing",
        "refund",
        "account",
        "refund",
        "refund",
        "delivery",
        "technical",
        "delivery",
        "technical",
        "billing",
        "technical",
        "account",
        "account",
        "delivery",
        "billing"
      ],
      "matches": {
        "prior": [
          1,
          1,
          1,
          1,
          1,
          1,
          1,
          1,
          1,
          1,
          1,
          1,
          1,
          1,
          1
        ],
        "base": [
          0,
          0,
          0,
          1,
          1,
          1,
          1,
          0,
          1,
          0,
          1,
          0,
          1,
          1,
          0
        ],
        "direct": [
          1,
          1,
          1,
          1,
          1,
          1,
          1,
          1,
          1,
          1,
          1,
          1,
          1,
          1,
          0
        ],
        "practice": [
          1,
          1,
          1,
          1,
          1,
          1,
          0,
          1,
          1,
          1,
          1,
          1,
          1,
          1,
          1
        ]
      }
    },
    "changed": [
      {
        "text": "I am writing because the charging dock for my earbuds stopped working. The light stays red and the buds never charge, even overnight.",
        "target": "technical",
        "before": "technical",
        "after": "billing"
      },
      {
        "text": "Hello, I want to add a second payment method to my account as a backup. My current card expires soon and I would rather avoid a failed charge. Where do I set that up?",
        "target": "billing",
        "before": "account",
        "after": "billing"
      }
    ],
    "pairs": {
      "gains": 5,
      "losses": 6
    }
  }
}
export const scoreFile = "{\n  \"comparison\": {\n    \"developmentOnly\": true,\n    \"means\": {\n      \"base\": 14,\n      \"direct30\": 18,\n      \"starter20\": 14.666666666666666,\n      \"studio70\": 12.666666666666666\n    },\n    \"n\": 60,\n    \"paired\": {\n      \"base\": {\n        \"interval\": [\n          -13.89,\n          8.89\n        ],\n        \"pp\": -2.22\n      },\n      \"direct30\": {\n        \"interval\": [\n          -18.89,\n          1.11\n        ],\n        \"pp\": -8.89\n      },\n      \"starter20\": {\n        \"interval\": [\n          -13.33,\n          6.11\n        ],\n        \"pp\": -3.33\n      }\n    },\n    \"runs\": [\n      {\n        \"byTopic\": {\n          \"base\": {\n            \"account\": [\n              7,\n              15\n            ],\n            \"billing\": [\n              6,\n              16\n            ],\n            \"delivery\": [\n              0,\n              7\n            ],\n            \"refund\": [\n              0,\n              8\n            ],\n            \"technical\": [\n              1,\n              14\n            ]\n          },\n          \"direct30\": {\n            \"account\": [\n              3,\n              15\n            ],\n            \"billing\": [\n              4,\n              16\n            ],\n            \"delivery\": [\n              5,\n              7\n            ],\n            \"refund\": [\n              2,\n              8\n            ],\n            \"technical\": [\n              9,\n              14\n            ]\n          },\n          \"starter20\": {\n            \"account\": [\n              2,\n              15\n            ],\n            \"billing\": [\n              1,\n              16\n            ],\n            \"delivery\": [\n              3,\n              7\n            ],\n            \"refund\": [\n              2,\n              8\n            ],\n            \"technical\": [\n              4,\n              14\n            ]\n          },\n          \"studio70\": {\n            \"account\": [\n              7,\n              15\n            ],\n            \"billing\": [\n              1,\n              16\n            ],\n            \"delivery\": [\n              6,\n              7\n            ],\n            \"refund\": [\n              1,\n              8\n            ],\n            \"technical\": [\n              0,\n              14\n            ]\n          }\n        },\n        \"correct\": {\n          \"base\": 14,\n          \"direct30\": 23,\n          \"starter20\": 12,\n          \"studio70\": 15\n        },\n        \"hardware\": \"NVIDIA RTX PRO 6000 Blackwell Server Edition\",\n        \"receipt\": \"93863969eb7b245dea82a313a21c0d91a8dde4fa1178e70df7a1d48b46b87f01\",\n        \"seconds\": 556,\n        \"seed\": 17\n      },\n      {\n        \"byTopic\": {\n          \"base\": {\n            \"account\": [\n              7,\n              15\n            ],\n            \"billing\": [\n              6,\n              16\n            ],\n            \"delivery\": [\n              0,\n              7\n            ],\n            \"refund\": [\n              0,\n              8\n            ],\n            \"technical\": [\n              1,\n              14\n            ]\n          },\n          \"direct30\": {\n            \"account\": [\n              3,\n              15\n            ],\n            \"billing\": [\n              7,\n              16\n            ],\n            \"delivery\": [\n              4,\n              7\n            ],\n            \"refund\": [\n              1,\n              8\n            ],\n            \"technical\": [\n              1,\n              14\n            ]\n          },\n          \"starter20\": {\n            \"account\": [\n              3,\n              15\n            ],\n            \"billing\": [\n              4,\n              16\n            ],\n            \"delivery\": [\n              0,\n              7\n            ],\n            \"refund\": [\n              2,\n              8\n            ],\n            \"technical\": [\n              5,\n              14\n            ]\n          },\n          \"studio70\": {\n            \"account\": [\n              0,\n              15\n            ],\n            \"billing\": [\n              12,\n              16\n            ],\n            \"delivery\": [\n              0,\n              7\n            ],\n            \"refund\": [\n              0,\n              8\n            ],\n            \"technical\": [\n              2,\n              14\n            ]\n          }\n        },\n        \"correct\": {\n          \"base\": 14,\n          \"direct30\": 16,\n          \"starter20\": 14,\n          \"studio70\": 14\n        },\n        \"hardware\": \"NVIDIA RTX PRO 6000 Blackwell Server Edition\",\n        \"receipt\": \"be8de5b6922b8ecf23d61d519853d050695f9bc35d3ed1b83d29508f7cb6b083\",\n        \"seconds\": 542,\n        \"seed\": 29\n      },\n      {\n        \"byTopic\": {\n          \"base\": {\n            \"account\": [\n              7,\n              15\n            ],\n            \"billing\": [\n              6,\n              16\n            ],\n            \"delivery\": [\n              0,\n              7\n            ],\n            \"refund\": [\n              0,\n              8\n            ],\n            \"technical\": [\n              1,\n              14\n            ]\n          },\n          \"direct30\": {\n            \"account\": [\n              6,\n              15\n            ],\n            \"billing\": [\n              6,\n              16\n            ],\n            \"delivery\": [\n              0,\n              7\n            ],\n            \"refund\": [\n              1,\n              8\n            ],\n            \"technical\": [\n              2,\n              14\n            ]\n          },\n          \"starter20\": {\n            \"account\": [\n              5,\n              15\n            ],\n            \"billing\": [\n              3,\n              16\n            ],\n            \"delivery\": [\n              1,\n              7\n            ],\n            \"refund\": [\n              4,\n              8\n            ],\n            \"technical\": [\n              5,\n              14\n            ]\n          },\n          \"studio70\": {\n            \"account\": [\n              4,\n              15\n            ],\n            \"billing\": [\n              2,\n              16\n            ],\n            \"delivery\": [\n              2,\n              7\n            ],\n            \"refund\": [\n              0,\n              8\n            ],\n            \"technical\": [\n              1,\n              14\n            ]\n          }\n        },\n        \"correct\": {\n          \"base\": 14,\n          \"direct30\": 15,\n          \"starter20\": 18,\n          \"studio70\": 9\n        },\n        \"hardware\": \"NVIDIA RTX PRO 6000 Blackwell Server Edition\",\n        \"receipt\": \"1757936324be900cb88018c7f9c961fc503a27d03e2ef95ceeddc3729fd03958\",\n        \"seconds\": 532,\n        \"seed\": 43\n      }\n    ]\n  },\n  \"complete\": true,\n  \"halo\": \"db5cca3f2f529557a50dc9c76d116469dfbbdb32\",\n  \"model\": \"Qwen/Qwen3-0.6B\",\n  \"openrouter\": {\n    \"import\": {\n      \"calls\": 7,\n      \"receipt\": \"c97f0a3d430a687b2a00529c3184e1cb8fa9a217af3e9ff52b1311f6388751c0\",\n      \"usd\": 0.001299672\n    },\n    \"practice\": {\n      \"calls\": 11,\n      \"receipt\": \"89548aebc309cc05dbb68dc09739cee7d973b0deda576885ccd05d302ffa1ab2\",\n      \"usd\": 0.000349554\n    }\n  },\n  \"partner\": {\n    \"adapters\": {\n      \"reviewed22\": \"3dd286bd802261a1bf168e37570cd7f2bd2220d7916a09f29f187f703c46db30\"\n    },\n    \"counts\": {\n      \"base\": [\n        14,\n        14,\n        14\n      ],\n      \"reviewed\": [\n        23,\n        23,\n        23\n      ]\n    },\n    \"device\": \"NVIDIA RTX PRO 6000 Blackwell Server Edition\",\n    \"n\": 60,\n    \"receipt\": \"b77514e906cd02b19fa40f03696f403cda09033127d558541845d077cc2f72b3\",\n    \"seconds\": 404\n  },\n  \"protocol\": {\n    \"comparison\": \"60 development chats. Three independent classification fits per size, seeds 17, 29, 43. The prompted baseline has no fit. The extra 50 examples come from the Codex library.\",\n    \"partner\": \"Same 60. One classification fit at seed 17 on 20 starters plus 2 reviewed chats. Three evaluation orders per checkpoint.\",\n    \"scope\": \"Development only. Previously studied synthetic support chats and a fictional import. No official test result.\",\n    \"scoring\": \"Top tag agreement. Topic targets are synthetic. Order changes do not add observations.\",\n    \"trace_run\": \"15 synthetic checks. One seed 17 classification fit on 44 imports and one on the same 44 plus the 2 reviewed chats. Prior decisions from HY4 Flash.\",\n    \"words\": \"Exploratory tag-word SFT on the same projects. One seed 17 fit per size, three evaluation orders (17, 29, 43). Paired counts refer to the first order.\"\n  },\n  \"revision\": \"c1899de289a04d12100db370d81485cdf75e47ca\",\n  \"trace_run\": {\n    \"adapters\": {\n      \"direct\": \"c22d7fa4c7d7c71175986d79c034f94e50628d000937dc197fdbb2d6dc2d089c\",\n      \"practice\": \"bc7fbe794d0819cb4d3a703038c73de90c728cb895325f26deb14927363410bf\"\n    },\n    \"counts\": {\n      \"base\": [\n        3\n      ],\n      \"direct\": [\n        10\n      ],\n      \"practice\": [\n        9\n      ]\n    },\n    \"device\": \"NVIDIA RTX PRO 6000 Blackwell Server Edition\",\n    \"n\": 15,\n    \"practiceVsDirect\": {\n      \"gains\": 1,\n      \"losses\": 2\n    },\n    \"previousCorrect\": 15,\n    \"receipt\": \"4a56a35dce65f8ce0d100ad65647f5af2cc47f0d35161a566b89841a0d858619\",\n    \"seconds\": 739\n  },\n  \"words\": {\n    \"checks\": {\n      \"base\": [\n        8,\n        8,\n        8\n      ],\n      \"import44\": [\n        14,\n        14,\n        14\n      ],\n      \"import46\": [\n        14,\n        14,\n        14\n      ]\n    },\n    \"checks_paired\": {\n      \"import44_vs_base\": {\n        \"gains\": 6,\n        \"losses\": 0\n      },\n      \"import46_vs_base\": {\n        \"gains\": 7,\n        \"losses\": 1\n      },\n      \"import46_vs_import44\": {\n        \"gains\": 1,\n        \"losses\": 1\n      }\n    },\n    \"dev\": {\n      \"base\": [\n        20,\n        20,\n        20\n      ],\n      \"public20\": [\n        53,\n        53,\n        53\n      ],\n      \"reviewed22\": [\n        52,\n        52,\n        52\n      ]\n    },\n    \"dev_paired\": {\n      \"public20_vs_base\": {\n        \"gains\": 36,\n        \"losses\": 3\n      },\n      \"reviewed22_vs_base\": {\n        \"gains\": 32,\n        \"losses\": 0\n      },\n      \"reviewed22_vs_public20\": {\n        \"gains\": 5,\n        \"losses\": 6\n      }\n    },\n    \"device\": \"NVIDIA RTX PRO 6000 Blackwell Server Edition\",\n    \"receipt\": \"e41e041ab4c6b32878e3432035ffcff46fcbaa16419f00f32a3918cc85f8bc05\",\n    \"seconds\": 624,\n    \"weights\": {\n      \"import44\": \"4c59322c94b79f8e9387198386bd5d04b4a08aa90c2e7c9e682b75737c6cf7bf\",\n      \"import46\": \"adfae82c0f3f131e316dcc0e884ef7151327d1de6ae939c171442a2e956a8e3a\",\n      \"public20\": \"1045448c11bb02c5f93a153797a2c5b7500ee1f46d5cb32de1579f09c158c5e3\",\n      \"reviewed22\": \"d06876d06f5d2daecf6bdda5cf22997d51ca40d1b6a86cb1c34c48f4cf958a87\"\n    }\n  }\n}\n"
