import org.jlleitschuh.gradle.ktlint.reporter.ReporterType

plugins {
    kotlin("jvm") version "2.5.0"
    application
    id("org.jlleitschuh.gradle.ktlint") version "14.2.0"
}

group = "org.example"
version = "1.0-SNAPSHOT"

repositories {
    mavenCentral()
}

val preparationRuntime =
    configurations.create("preparationRuntime") {
        isCanBeConsumed = false
    }

configurations.compileOnly {
    extendsFrom(preparationRuntime)
}

dependencies {
    implementation("ai.djl:api:0.40.0")
    implementation("ai.djl.onnxruntime:onnxruntime-engine:0.40.0")
    implementation("ai.djl.huggingface:tokenizers:0.40.0")
    implementation("com.knuddels:jtokkit:1.1.0")
    implementation("com.google.code.gson:gson:2.13.1")
    runtimeOnly("ai.djl.pytorch:pytorch-engine:0.40.0")
    add(preparationRuntime.name, "org.apache.opennlp:opennlp-tools:2.5.4")
    add(preparationRuntime.name, "org.apache.opennlp:opennlp-models-tokenizer-en:1.3.0")
    add(preparationRuntime.name, "org.apache.opennlp:opennlp-models-pos-en:1.3.0")
    add(preparationRuntime.name, "org.apache.opennlp:opennlp-models-lemmatizer-en:1.3.0")
    add(preparationRuntime.name, "org.apache.parquet:parquet-hadoop:1.15.2")
    add(preparationRuntime.name, "org.apache.hadoop:hadoop-client-api:3.4.1")
    add(preparationRuntime.name, "org.apache.hadoop:hadoop-client-runtime:3.4.1")
    add(preparationRuntime.name, "com.ibm.icu:icu4j:76.1")
    testImplementation(kotlin("test"))
}

application {
    mainClass.set("org.example.MainKt")
}

kotlin {
    jvmToolchain(21)
}

tasks.named<JavaExec>("run") {
    standardInput = System.`in`
}

tasks.register<JavaExec>("trainKotlin") {
    group = "application"
    description = "Fine-tune mBERT using DJL and the PyTorch engine"
    classpath = sourceSets.main.get().runtimeClasspath
    mainClass.set("org.example.training.TrainKt")
}

tasks.register<JavaExec>("prepareKotlin") {
    group = "application"
    description = "Prepare labeled MeetingBank sequences for Kotlin mBERT training"
    classpath = sourceSets.main.get().runtimeClasspath + preparationRuntime
    mainClass.set("org.example.training.PrepareKt")
    for (option in listOf("base-model", "output", "input-parquet", "window-radius", "seed")) {
        providers.gradleProperty("llmlingua.prepare.$option").orNull?.let { args("--$option", it) }
    }
}

tasks.test {
    useJUnitPlatform()
}

ktlint {
    version.set("1.8.0")
    verbose.set(true)
    outputToConsole.set(true)
    coloredOutput.set(true)
    reporters {
        reporter(ReporterType.CHECKSTYLE)
        reporter(ReporterType.JSON)
        reporter(ReporterType.HTML)
    }
    filter {
        exclude("**/style-violations.kt")
    }
}
