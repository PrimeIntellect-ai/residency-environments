# Task image for lean-bump, filled in and built by build.py.
# The build tree is deleted at the end, so the agent sees only /workspace, the Mathlib packages and the grader.
FROM ubuntu:24.04@sha256:261d8cb462e9e7dba34577fd5e443220b1d9cc650157958bbab4523a5c5124e2
ARG PROJECT
ARG REPO
ARG COMMIT
ARG FLAGS=""
ARG TASK
ARG MATHLIB_OLD
ENV DEBIAN_FRONTEND=noninteractive PATH=/root/.cargo/bin:/root/.elan/bin:$PATH
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends \
      ca-certificates curl git bubblewrap python3 xz-utils zstd findutils build-essential \
    && rm -rf /var/lib/apt/lists/*
RUN curl -sSfL https://github.com/leanprover/elan/releases/latest/download/elan-x86_64-unknown-linux-gnu.tar.gz | tar xz -C /tmp \
    && /tmp/elan-init -y --default-toolchain none >/dev/null 2>&1
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal >/dev/null 2>&1 \
    && git clone -q https://github.com/ammkrn/nanoda_lib.git /root/nanoda_lib \
    && cd /root/nanoda_lib && git checkout -q 3a2407216ee84a75f9e1aead6803d0578be06ae7 \
    && cargo build --release --locked --bin nanoda_bin 2>&1 | tail -1
COPY ctx/ /opt/lb/
WORKDIR /opt/lb
RUN mkdir -p work/nanoda/target/release work/proj \
    && cp /root/nanoda_lib/target/release/nanoda_bin work/nanoda/target/release/ \
    && git clone -q --filter=blob:none https://github.com/${REPO}.git work/proj/${PROJECT}
RUN python3 tasks/build_task.py --repo work/proj/${PROJECT} --commit ${COMMIT} --work work --flags="${FLAGS}" --prepare-only \
    ; python3 -c "import json,sys; j=json.load(open('work/tasks/${TASK}/task.json')); print(j['status'], j.get('reason')); sys.exit(0 if j['status']=='valid' else 1)"
RUN set -e; T=work/tasks/${TASK}; L=/opt/lean-bump; mkdir -p $L \
    && VER=$(cut -d: -f2 $T/start/lean-toolchain | tr -d '\n') \
    && cp -a /root/.elan /opt/elan && echo "/opt/elan/toolchains/leanprover--lean4---${VER}/bin" > $L/toolchain \
    && for b in /opt/elan/toolchains/leanprover--lean4---${VER}/bin/*; do ln -sf $b /usr/local/bin/$(basename $b); done \
    && mv $T/ref/.lake/packages $L/packages && ln -s $L/packages $T/ref/.lake/packages \
    && ( cd $L/packages/mathlib \
         && git diff --stat ${MATHLIB_OLD} HEAD >/dev/null \
         && P=$(git diff --name-only --diff-filter=M ${MATHLIB_OLD} HEAD | head -1) \
         && git cat-file -e "${MATHLIB_OLD}:${P:-Mathlib.lean}" ) \
    && mv $T/ref $L/ref && cp -a $T/start $L/start && mkdir -p $L/start/.lake && ln -s $L/packages $L/start/.lake/packages \
    && cp $T/targets.json $L/targets.json && cp -a work/checkers/${VER} $L/checker \
    && cp work/nanoda/target/release/nanoda_bin $L/nanoda && printf '%s' "${FLAGS}" > $L/flags \
    && cp grade_project.py $L/grade_project.py && cp images/grade.sh $L/grade.sh \
    && mkdir -p /workspace/.lake && cp -a $T/start/. /workspace/ && ln -s $L/packages /workspace/.lake/packages \
    && python3 -c "import json,sys; d=json.load(open(sys.argv[1])); json.dump({'targets': d['targets']}, open(sys.argv[2], 'w'), indent=1)" $T/targets.json /workspace/targets.json \
    && useradd -m agent && chown -R agent /workspace \
    && chmod 700 $L/ref $L/start $L/checker $L/nanoda $L/grade_project.py && chmod 755 $L/grade.sh $L \
    && chmod -R a+rX /opt/elan $L/packages \
    && git config --system --add safe.directory '*' \
    && cd / && rm -rf /opt/lb /root/nanoda_lib
WORKDIR /workspace
