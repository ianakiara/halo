"""Compressed 2-level Unicode 16.0.0 character category and NFC-safety lookup table."""

# Unicode 16.0 2-level category lookup table (stage1[4352] + stage2[36864] = 41,216 B raw, 2,636 B zlib).
# Bit layout: 1=Ll, 2=Lu|Lt, 4=Lm|Lo, 8=M, 16=N, 32=whitespace, 64=NFC_SAFE.
# Copyright © 1991-2024 Unicode, Inc. All rights reserved.
# Distributed under the Terms of Use in https://www.unicode.org/copyright.html.
# Unicode License V3 (COPYRIGHT AND PERMISSION NOTICE):
#
# NOTICE TO USER: Carefully read the following legal agreement. BY
# DOWNLOADING, INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR
# SOFTWARE, YOU UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE
# TERMS AND CONDITIONS OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT
# DOWNLOAD, INSTALL, COPY, DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.
#
# Permission is hereby granted, free of charge, to any person obtaining a
# copy of data files and any associated documentation (the "Data Files") or
# software and any associated documentation (the "Software") to deal in the
# Data Files or Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, and/or sell
# copies of the Data Files or Software, and to permit persons to whom the
# Data Files or Software are furnished to do so, provided that either (a)
# this copyright and permission notice appear with all copies of the Data
# Files or Software, or (b) this copyright and permission notice appear in
# associated Documentation.
#
# THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
# KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
# THIRD PARTY RIGHTS.
#
# IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
# BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
# OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
# WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
# ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
# FILES OR SOFTWARE.
#
# Except as contained in this notice, the name of a copyright holder shall
# not be used in advertising or otherwise to promote the sale, use or other
# dealings in these Data Files or Software without prior written
# authorization of the copyright holder.
#
# SPDX-License-Identifier: Unicode-3.0
_UNICODE16_LUT_ZLIB_B64 = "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"
