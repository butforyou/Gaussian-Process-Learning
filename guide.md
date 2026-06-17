# Hive 大数据平台搭建指南

适用于刚租的云服务器（CentOS 7 / Ubuntu 20.04+），从头搭建 Hadoop + Hive 环境。

---

## 0. 环境概览

最终你会得到以下组件协同工作：

```
┌─────────────────────────────────────────┐
│                  Hive                    │
│          (SQL → MapReduce/Tez)           │
├─────────────────────────────────────────┤
│              Hadoop YARN                 │
│           (资源调度 & 任务执行)            │
├─────────────────────────────────────────┤
│              Hadoop HDFS                 │
│            (分布式文件系统)                │
├─────────────────────────────────────────┤
│           MySQL / MariaDB                │
│          (Hive 元数据存储)                 │
└─────────────────────────────────────────┘
```

| 组件 | 版本建议 | 说明 |
|------|---------|------|
| JDK | 8 / 11 | Hadoop 生态首选 Java 8 |
| Hadoop | 3.3.x | HDFS + YARN |
| MySQL | 8.0 / MariaDB 10.x | Hive 元数据库 |
| Hive | 3.1.x | 数据仓库引擎 |

---

## 1. 服务器基础配置

### 1.1 更新系统 & 安装基础工具

```bash
# CentOS
sudo yum update -y
sudo yum install -y wget vim net-tools lrzsz

# Ubuntu
sudo apt update && sudo apt upgrade -y
sudo apt install -y wget vim net-tools lrzsz
```

### 1.2 配置主机名和 hosts

```bash
# 设置主机名
sudo hostnamectl set-hostname hadoop01

# 编辑 /etc/hosts，添加：
# 127.0.0.1  hadoop01
# <你的公网IP或内网IP>  hadoop01
```

### 1.3 关闭防火墙（测试环境）或开放端口

```bash
# 测试环境直接关
sudo systemctl stop firewalld    # CentOS
sudo systemctl disable firewalld

sudo ufw disable                  # Ubuntu

# 生产环境请按需开放端口：
# 9870  - HDFS NameNode Web UI
# 8088  - YARN ResourceManager Web UI
# 10000 - HiveServer2
# 9083  - Hive Metastore
# 3306  - MySQL
```

### 1.4 配置 SSH 免密登录

```bash
ssh-keygen -t rsa -P '' -f ~/.ssh/id_rsa
cat ~/.ssh/id_rsa.pub >> ~/.ssh/authorized_keys
chmod 600 ~/.ssh/authorized_keys
# 验证
ssh localhost
```

---

## 2. 安装 JDK

```bash
# 方式一：yum/apt 安装
# CentOS
sudo yum install -y java-1.8.0-openjdk-devel

# Ubuntu
sudo apt install -y openjdk-8-jdk

# 方式二：手动安装（推荐，可控制版本）
wget https://repo.huaweicloud.com/java/jdk/8u202-b08/jdk-8u202-linux-x64.tar.gz
sudo tar -zxf jdk-8u202-linux-x64.tar.gz -C /usr/local/

# 配置环境变量
cat >> ~/.bashrc << 'EOF'
export JAVA_HOME=/usr/local/jdk1.8.0_202
export PATH=$JAVA_HOME/bin:$PATH
export CLASSPATH=.:$JAVA_HOME/lib/dt.jar:$JAVA_HOME/lib/tools.jar
EOF

source ~/.bashrc
java -version   # 验证
```

---

## 3. 安装 Hadoop

### 3.1 下载和解压

```bash
cd ~
wget https://archive.apache.org/dist/hadoop/common/hadoop-3.3.6/hadoop-3.3.6.tar.gz
sudo tar -zxf hadoop-3.3.6.tar.gz -C /usr/local/
sudo mv /usr/local/hadoop-3.3.6 /usr/local/hadoop
sudo chown -R $(whoami):$(whoami) /usr/local/hadoop
```

### 3.2 配置环境变量

```bash
cat >> ~/.bashrc << 'EOF'
export HADOOP_HOME=/usr/local/hadoop
export PATH=$HADOOP_HOME/bin:$HADOOP_HOME/sbin:$PATH
export HADOOP_CONF_DIR=$HADOOP_HOME/etc/hadoop
EOF

source ~/.bashrc
```

### 3.3 创建需要的目录

```bash
mkdir -p /tmp/hadoop/dfs/name
mkdir -p /tmp/hadoop/dfs/data
mkdir -p /tmp/hadoop/dfs/namesecondary
```

### 3.4 配置 core-site.xml

编辑 `/usr/local/hadoop/etc/hadoop/core-site.xml`：

```xml
<configuration>
    <!-- NameNode 地址 -->
    <property>
        <name>fs.defaultFS</name>
        <value>hdfs://hadoop01:9000</value>
    </property>
    <!-- Hadoop 临时目录 -->
    <property>
        <name>hadoop.tmp.dir</name>
        <value>/tmp/hadoop</value>
    </property>
    <!-- 允许客户端访问的用户 -->
    <property>
        <name>hadoop.http.staticuser.user</name>
        <value>root</value>
    </property>
</configuration>
```

### 3.5 配置 hdfs-site.xml

编辑 `/usr/local/hadoop/etc/hadoop/hdfs-site.xml`：

```xml
<configuration>
    <!-- NameNode 数据目录 -->
    <property>
        <name>dfs.namenode.name.dir</name>
        <value>/tmp/hadoop/dfs/name</value>
    </property>
    <!-- DataNode 数据目录 -->
    <property>
        <name>dfs.datanode.data.dir</name>
        <value>/tmp/hadoop/dfs/data</value>
    </property>
    <!-- Secondary NameNode 目录 -->
    <property>
        <name>dfs.namenode.checkpoint.dir</name>
        <value>/tmp/hadoop/dfs/namesecondary</value>
    </property>
    <!-- 副本数（单节点设为1） -->
    <property>
        <name>dfs.replication</name>
        <value>1</value>
    </property>
    <!-- 允许 WebHDFS -->
    <property>
        <name>dfs.webhdfs.enabled</name>
        <value>true</value>
    </property>
</configuration>
```

### 3.6 配置 yarn-site.xml

编辑 `/usr/local/hadoop/etc/hadoop/yarn-site.xml`：

```xml
<configuration>
    <property>
        <name>yarn.nodemanager.aux-services</name>
        <value>mapreduce_shuffle</value>
    </property>
    <property>
        <name>yarn.nodemanager.env-whitelist</name>
        <value>JAVA_HOME,HADOOP_COMMON_HOME,HADOOP_HDFS_HOME,HADOOP_CONF_DIR,CLASSPATH_PREPEND_DISTCACHE,HADOOP_YARN_HOME,HADOOP_MAPRED_HOME</value>
    </property>
</configuration>
```

### 3.7 配置 mapred-site.xml

```bash
cp /usr/local/hadoop/etc/hadoop/mapred-site.xml.template \
   /usr/local/hadoop/etc/hadoop/mapred-site.xml
```

编辑 `/usr/local/hadoop/etc/hadoop/mapred-site.xml`：

```xml
<configuration>
    <property>
        <name>mapreduce.framework.name</name>
        <value>yarn</value>
    </property>
</configuration>
```

### 3.8 配置 hadoop-env.sh

编辑 `/usr/local/hadoop/etc/hadoop/hadoop-env.sh`，添加：

```bash
export JAVA_HOME=/usr/local/jdk1.8.0_202
export HDFS_NAMENODE_USER=root
export HDFS_DATANODE_USER=root
export HDFS_SECONDARYNAMENODE_USER=root
export YARN_RESOURCEMANAGER_USER=root
export YARN_NODEMANAGER_USER=root
```

### 3.9 格式化 NameNode 并启动 Hadoop

```bash
# 格式化（仅首次！）
hdfs namenode -format

# 启动 HDFS + YARN
start-dfs.sh
start-yarn.sh

# 验证进程（应看到 NameNode, DataNode, ResourceManager, NodeManager）
jps
```

### 3.10 创建 Hive 所需的 HDFS 目录

```bash
hdfs dfs -mkdir -p /user/hive/warehouse
hdfs dfs -mkdir -p /tmp/hive
hdfs dfs -chmod -R 777 /user/hive/warehouse
hdfs dfs -chmod -R 777 /tmp/hive
```

---

## 4. 安装 MySQL（Hive 元数据库）

### 4.1 安装 MySQL 8.0

```bash
# CentOS
sudo yum install -y https://dev.mysql.com/get/mysql80-community-release-el7-3.noarch.rpm
sudo yum install -y mysql-community-server

# Ubuntu
sudo apt install -y mysql-server
```

### 4.2 启动并初始化

```bash
sudo systemctl start mysqld
sudo systemctl enable mysqld

# CentOS 获取临时密码
sudo grep 'temporary password' /var/log/mysqld.log

# 安全初始化
sudo mysql_secure_installation
```

### 4.3 创建 Hive 元数据库和用户

```sql
mysql -u root -p

-- 创建 hive 用户和数据库
CREATE USER 'hive'@'localhost' IDENTIFIED BY 'Hive@123456';
CREATE DATABASE hive_metastore;
GRANT ALL PRIVILEGES ON hive_metastore.* TO 'hive'@'localhost';
FLUSH PRIVILEGES;
EXIT;
```

> 将 `Hive@123456` 替换为你自己的密码，后续配置会用到。

---

## 5. 安装 Hive

### 5.1 下载和解压

```bash
cd ~
wget https://archive.apache.org/dist/hive/hive-3.1.3/apache-hive-3.1.3-bin.tar.gz
sudo tar -zxf apache-hive-3.1.3-bin.tar.gz -C /usr/local/
sudo mv /usr/local/apache-hive-3.1.3-bin /usr/local/hive
sudo chown -R $(whoami):$(whoami) /usr/local/hive
```

### 5.2 配置环境变量

```bash
cat >> ~/.bashrc << 'EOF'
export HIVE_HOME=/usr/local/hive
export PATH=$HIVE_HOME/bin:$PATH
EOF

source ~/.bashrc
```

### 5.3 配置 hive-env.sh

```bash
cp /usr/local/hive/conf/hive-env.sh.template /usr/local/hive/conf/hive-env.sh
```

编辑 `/usr/local/hive/conf/hive-env.sh`，添加：

```bash
export HADOOP_HOME=/usr/local/hadoop
export HIVE_CONF_DIR=/usr/local/hive/conf
export HIVE_AUX_JARS_PATH=/usr/local/hive/lib
```

### 5.4 配置 hive-site.xml

创建 `/usr/local/hive/conf/hive-site.xml`：

```xml
<configuration>
    <!-- Hive 仓库在 HDFS 上的位置 -->
    <property>
        <name>hive.metastore.warehouse.dir</name>
        <value>/user/hive/warehouse</value>
    </property>

    <!-- Hive 临时目录 -->
    <property>
        <name>hive.exec.scratchdir</name>
        <value>/tmp/hive</value>
    </property>

    <!-- JDBC 连接 MySQL 元数据库 -->
    <property>
        <name>javax.jdo.option.ConnectionURL</name>
        <value>jdbc:mysql://localhost:3306/hive_metastore?createDatabaseIfNotExist=true&amp;useSSL=false</value>
    </property>
    <property>
        <name>javax.jdo.option.ConnectionDriverName</name>
        <value>com.mysql.cj.jdbc.Driver</value>
    </property>
    <property>
        <name>javax.jdo.option.ConnectionUserName</name>
        <value>hive</value>
    </property>
    <property>
        <name>javax.jdo.option.ConnectionPassword</name>
        <value>Hive@123456</value>
    </property>

    <!-- 禁用严格模式（测试环境） -->
    <property>
        <name>hive.metastore.schema.verification</name>
        <value>false</value>
    </property>

    <!-- HiveServer2 配置 -->
    <property>
        <name>hive.server2.thrift.port</name>
        <value>10000</value>
    </property>
    <property>
        <name>hive.server2.thrift.bind.host</name>
        <value>0.0.0.0</value>
    </property>
    <property>
        <name>hive.metastore.uris</name>
        <value>thrift://0.0.0.0:9083</value>
    </property>

    <!-- 动态分区 -->
    <property>
        <name>hive.exec.dynamic.partition</name>
        <value>true</value>
    </property>
    <property>
        <name>hive.exec.dynamic.partition.mode</name>
        <value>nonstrict</value>
    </property>
</configuration>
```

### 5.5 下载 MySQL JDBC 驱动

```bash
cd /usr/local/hive/lib
wget https://repo1.maven.org/maven2/mysql/mysql-connector-java/8.0.33/mysql-connector-java-8.0.33.jar
```

### 5.6 初始化 Hive 元数据库

```bash
schematool -dbType mysql -initSchema
```

看到 `schemaTool completed` 即为成功。

---

## 6. 启动 Hive 服务

### 6.1 启动 Metastore（先在一个终端）

```bash
hive --service metastore &
# 或后台运行
nohup hive --service metastore > /tmp/metastore.log 2>&1 &
```

### 6.2 启动 HiveServer2（另一个终端）

```bash
nohup hiveserver2 > /tmp/hiveserver2.log 2>&1 &
```

### 6.3 进入 Hive CLI

```bash
hive
```

或者通过 beeline 连接（推荐验证方式）：

```bash
beeline -u jdbc:hive2://localhost:10000 -n root
```

---

## 7. 验证测试

在 Hive CLI 或 beeline 中执行：

```sql
-- 创建测试表
CREATE TABLE test_table (
    id INT,
    name STRING,
    created_date DATE
)
ROW FORMAT DELIMITED
FIELDS TERMINATED BY ','
STORED AS TEXTFILE;

-- 插入数据
INSERT INTO test_table VALUES
(1, 'Alice', '2025-01-01'),
(2, 'Bob', '2025-01-02');

-- 查询
SELECT * FROM test_table;

-- 删除测试表
DROP TABLE test_table;
```

---

## 8. 配置 Tez 引擎（可选，推荐）

Hive 默认使用 MapReduce 执行，Tez 可大幅提升速度。

### 8.1 下载 Tez

```bash
cd ~
wget https://archive.apache.org/dist/tez/0.10.2/apache-tez-0.10.2-bin.tar.gz
sudo tar -zxf apache-tez-0.10.2-bin.tar.gz -C /usr/local/
sudo mv /usr/local/apache-tez-0.10.2-bin /usr/local/tez
sudo chown -R $(whoami):$(whoami) /usr/local/tez
```

### 8.2 上传 Tez 到 HDFS

```bash
hdfs dfs -mkdir -p /user/tez
hdfs dfs -put /usr/local/tez/tez-*.tar.gz /user/tez/
```

### 8.3 创建 tez-site.xml

编辑 `/usr/local/hadoop/etc/hadoop/tez-site.xml`：

```xml
<configuration>
    <property>
        <name>tez.lib.uris</name>
        <value>hdfs://hadoop01:9000/user/tez/tez-0.10.2.tar.gz</value>
    </property>
</configuration>
```

### 8.4 在 Hive 中启用 Tez

编辑 `hive-site.xml` 添加：

```xml
<property>
    <name>hive.execution.engine</name>
    <value>tez</value>
</property>
<property>
    <name>hive.tez.container.size</name>
    <value>1024</value>
</property>
```

---

## 9. 常用启停命令速查

```bash
# === Hadoop ===
start-dfs.sh          # 启动 HDFS（NameNode + DataNode）
stop-dfs.sh           # 停止 HDFS
start-yarn.sh         # 启动 YARN（ResourceManager + NodeManager）
stop-yarn.sh          # 停止 YARN
start-all.sh          # 一键启动 HDFS + YARN
stop-all.sh           # 一键停止

# === MySQL ===
sudo systemctl start mysqld
sudo systemctl stop mysqld

# === Hive ===
hive --service metastore &          # 启动 Metastore（先于 HiveServer2）
hiveserver2 &                        # 启动 HiveServer2

# === 检查服务 ===
jps                                  # 查看 Java 进程
netstat -tlnp | grep -E "9083|10000"  # 查看 Hive 端口
```

---

## 10. Web UI 访问

如果服务器有公网 IP 且端口已开放：

| 服务 | URL | 端口 |
|------|-----|------|
| HDFS NameNode | `http://<服务器IP>:9870` | 9870 |
| YARN ResourceManager | `http://<服务器IP>:8088` | 8088 |
| HiveServer2 (JDBC) | `jdbc:hive2://<服务器IP>:10000` | 10000 |

> 如果是云服务器，记得在**安全组**中放行以上端口。

---

## 11. 常见问题排查

### 11.1 Hive Metastore 初始化失败

```bash
# 检查 MySQL 是否运行
sudo systemctl status mysqld
# 检查 hive 用户是否可以连接
mysql -u hive -p -e "USE hive_metastore"
# 删除旧数据重新初始化
mysql -u root -p -e "DROP DATABASE hive_metastore; CREATE DATABASE hive_metastore;"
schematool -dbType mysql -initSchema
```

### 11.2 Hive 查询报 "Cannot create directory"

```bash
# 检查 HDFS 权限
hdfs dfs -chmod -R 777 /user/hive/warehouse
hdfs dfs -chmod -R 777 /tmp/hive
```

### 11.3 找不到 MySQL 驱动

```bash
# 确认 jar 包在 Hive lib 目录下
ls /usr/local/hive/lib/mysql-connector-*
```

### 11.4 NameNode 无法启动

```bash
# 检查是否格式化过
ls /tmp/hadoop/dfs/name/current/
# 如果需要重新格式化（会删除所有数据！）
stop-all.sh
rm -rf /tmp/hadoop/dfs/
hdfs namenode -format
start-all.sh
```

### 11.5 端口被占用

```bash
# 查找占用进程
netstat -tlnp | grep <端口号>
# 或
lsof -i:<端口号>
```

---

全程预计耗时 30-60 分钟（取决于网络下载速度）。建议先在测试服务器上走一遍流程。
