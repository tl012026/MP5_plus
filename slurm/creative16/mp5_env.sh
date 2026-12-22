# MP5_plus environment. Paths hard-coded: the MineDojo image sets USER=user.
export SCR=/scratch/jl16678
export MP5=$SCR/cv_project_2026/MP5_plus
export GRADLE_USER_HOME=$SCR/.gradle
export PIP_CACHE_DIR=$SCR/.pip_cache
export SINGULARITY_CACHEDIR=$SCR/.sing_cache
export APPTAINER_CACHEDIR=$SCR/.sing_cache
export PYTHONUSERBASE=$SCR/env/mp5_pyuser
export PATH=$PYTHONUSERBASE/bin:$PATH
export JAVA_TOOL_OPTIONS="-Djava.net.preferIPv4Stack=true"
# No Gradle daemon: it outlives `apptainer exec`, and the next MineDojo launch reuses it after
# the image is unmounted ("Unable to find package java.lang in classpath or bootclasspath").
export GRADLE_OPTS="-Dorg.gradle.daemon=false"
export MP5_ENV_FILE=$SCR/mp5_env.sh
